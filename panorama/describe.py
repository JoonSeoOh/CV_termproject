"""SIFT descriptor.

Baseline (Lecture 6, slides 86-91, and the handout; the starting point of E1b):
  a 16 x 16 window around the key-point AT THE SELECTED SCALE (the Gaussian image of its octave
  and layer); dominant orientation = peak of a 36-bin (10 deg) magnitude histogram of that window;
  the window turned to that orientation (handout: "a 16x16 window turned to that orientation");
  4 x 4 cells of 8-bin (45 deg) histograms; normalized to unit length.

Every change to it is a flag in DescriptorConfig, so that E1b can add improvements one at a time
and remove each one from the final version (ablation).
"""
from dataclasses import dataclass, replace
import numpy as np

from .filters import gaussian_blur, central_diff, sample_bilinear, sample_nearest


@dataclass(frozen=True)
class DescriptorConfig:
    # where the 16 x 16 window is sampled
    #   "octave" : Gaussian image of the key-point's octave/layer, 1 octave-pixel per sample (lecture)
    #   "scale"  : same image, sample spacing proportional to the key-point scale (Lowe Sec. 6.1)
    #   "fixed"  : full-resolution image, 1 pixel per sample (scale ignored; for comparison only)
    window: str = "octave"
    orient_lowe: bool = False     # orientation from a Gaussian-weighted (1.5 sigma) circular region (Lowe Sec. 5)
    interp: bool = False          # bilinear sampling of the rotated grid instead of nearest
    gauss_weight: bool = False    # Gaussian weight over the window, sigma = half its width
    trilinear: bool = False       # soft assignment to neighbouring cells and orientation bins
    multi_orient: bool = False    # parabolic peak interpolation + extra peaks >= 80 % of the max
    clip: float = 0.0             # clip normalized entries at this value and renormalize (0 = off)
    rootsift: bool = False        # Hellinger kernel: L1 normalize then sqrt (Arandjelovic 2012)
    magnification: float = 3.0    # cell width = magnification * sigma (window="scale")

    def with_(self, **kw):
        return replace(self, **kw)


BASELINE = DescriptorConfig()


class _GradCache:
    def __init__(self, gray, ss):
        self.gray, self.ss, self.cache = gray, ss, {}

    def get(self, key):
        if key not in self.cache:
            if key == "fixed":
                img = gaussian_blur(self.gray, 1.0)
            elif key[0] == "harris":
                img = gaussian_blur(self.gray, key[1])
            else:
                o, l = key
                img = self.ss.gauss[o][l]
            self.cache[key] = central_diff(img)
        return self.cache[key]


def _sample(img, x, y, interp):
    return (sample_bilinear if interp else sample_nearest)(img, x, y, 0.0)[0]


def _orientations(gx, gy, cx, cy, sig, spacing, multi, lowe):
    """Dominant orientation(s) of each key-point from a 36-bin (10 deg) histogram.

    lowe=False (lecture): magnitude histogram of the same axis-aligned 16 x 16 window that the
                          descriptor uses (sample spacing `spacing`, one value per group).
    lowe=True  (Lowe 2004, Sec. 5): circular region of radius 3 * 1.5 sig, weighted by magnitude
                          and a Gaussian of 1.5 sig.
    Returns a list of (keypoint index, angle in radians).
    """
    if lowe:
        sw = 1.5 * sig
        R = int(np.ceil(3 * sw))
        d = np.arange(-R, R + 1, dtype=np.float64)
        dx, dy = np.meshgrid(d, d)
        keep = (dx ** 2 + dy ** 2) <= R * R
        dx, dy = dx[keep], dy[keep]
        wgt = np.exp(-(dx ** 2 + dy ** 2) / (2 * sw * sw))
    else:
        d = (np.arange(16, dtype=np.float64) - 7.5) * spacing
        dx, dy = np.meshgrid(d, d)
        dx, dy = dx.ravel(), dy.ravel()
        wgt = np.ones_like(dx)
    X = cx[:, None] + dx[None]
    Y = cy[:, None] + dy[None]
    sx, ok = sample_nearest(gx, X, Y)
    sy, _ = sample_nearest(gy, X, Y)
    mag = np.hypot(sx, sy) * wgt[None] * ok
    ang = np.mod(np.arctan2(sy, sx), 2 * np.pi)
    b = np.minimum((ang / (2 * np.pi) * 36).astype(int), 35)
    hist = np.zeros((len(cx), 36))
    np.add.at(hist, (np.repeat(np.arange(len(cx)), b.shape[1]), b.ravel()), mag.ravel())

    out = []
    if not multi:
        k = np.argmax(hist, 1)
        for i, ki in enumerate(k):
            out.append((i, (ki + 0.5) * 2 * np.pi / 36))
        return out
    # smooth the circular histogram a little, then take every local peak >= 80 % of the max
    for _ in range(2):
        hist = (np.roll(hist, 1, 1) + hist + np.roll(hist, -1, 1)) / 3.0
    left, right = np.roll(hist, 1, 1), np.roll(hist, -1, 1)
    peak = (hist > left) & (hist > right) & (hist >= 0.8 * hist.max(1, keepdims=True))
    for i, ki in zip(*np.nonzero(peak)):
        l, c, r = left[i, ki], hist[i, ki], right[i, ki]
        off = 0.5 * (l - r) / (l - 2 * c + r) if (l - 2 * c + r) != 0 else 0.0
        out.append((i, ((ki + 0.5 + off) % 36) * 2 * np.pi / 36))
    return out


def _descriptors(gx, gy, cx, cy, theta, spacing, cfg):
    """128-D descriptors for key-points at (cx, cy) with orientation theta (all arrays)."""
    n = len(cx)
    idx = np.arange(16, dtype=np.float64) - 7.5          # sample positions in a 16 x 16 grid
    u, v = np.meshgrid(idx, idx)                          # u: along x, v: along y
    u, v = u.ravel(), v.ravel()
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    sp = spacing[:, None]
    X = cx[:, None] + sp * (c * u[None] - s * v[None])
    Y = cy[:, None] + sp * (s * u[None] + c * v[None])
    sx = _sample(gx, X, Y, cfg.interp)
    sy = _sample(gy, X, Y, cfg.interp)
    mag = np.hypot(sx, sy)
    ang = np.mod(np.arctan2(sy, sx) - theta[:, None], 2 * np.pi)
    if cfg.gauss_weight:
        mag = mag * np.exp(-(u ** 2 + v ** 2) / (2 * 8.0 ** 2))[None]

    desc = np.zeros((n, 4, 4, 8))
    rows = np.repeat(np.arange(n), 256)
    if not cfg.trilinear:
        cu = np.repeat(((u + 7.5) // 4).astype(int)[None], n, 0).ravel()
        cv = np.repeat(((v + 7.5) // 4).astype(int)[None], n, 0).ravel()
        ob = np.minimum((ang / (2 * np.pi) * 8).astype(int), 7).ravel()
        np.add.at(desc, (rows, cv, cu, ob), mag.ravel())
    else:
        fu = np.repeat(((u + 7.5 + 0.5) / 4 - 0.5)[None], n, 0).ravel()
        fv = np.repeat(((v + 7.5 + 0.5) / 4 - 0.5)[None], n, 0).ravel()
        fo = (ang / (2 * np.pi) * 8 - 0.5).ravel()
        m = mag.ravel()
        u0, v0, o0 = np.floor(fu).astype(int), np.floor(fv).astype(int), np.floor(fo).astype(int)
        du, dv, do = fu - u0, fv - v0, fo - o0
        for a in (0, 1):
            wu = du if a else 1 - du
            for b in (0, 1):
                wv = dv if b else 1 - dv
                for g in (0, 1):
                    wo = do if g else 1 - do
                    uu, vv, oo = u0 + a, v0 + b, (o0 + g) % 8
                    ok = (uu >= 0) & (uu < 4) & (vv >= 0) & (vv < 4)
                    np.add.at(desc, (rows[ok], vv[ok], uu[ok], oo[ok]), (m * wu * wv * wo)[ok])
    desc = desc.reshape(n, 128)
    desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-12
    if cfg.clip > 0:
        desc = np.minimum(desc, cfg.clip)
        desc /= np.linalg.norm(desc, axis=1, keepdims=True) + 1e-12
    if cfg.rootsift:
        desc = np.sqrt(desc / (desc.sum(1, keepdims=True) + 1e-12))
    return desc.astype(np.float32)


def sift_describe(gray, kp, ss=None, cfg=BASELINE):
    """Describe key-points. Returns (keypoints, descriptors (M, 128) float32, source index (M,)).

    With multi_orient a key-point can yield several descriptors, so the returned key-points are
    the input ones repeated accordingly. `ss` is the ScaleSpace from sift_detect (None for Harris).
    """
    cache = _GradCache(gray, ss)
    groups = {}
    for i in range(len(kp)):
        if cfg.window == "fixed":
            key = "fixed"
        elif ss is None:                    # Harris: one image blurred to the fixed scale
            key = ("harris", float(kp.sigma[i]))
        else:
            key = (int(kp.octave[i]), int(np.clip(np.rint(kp.layer[i]), 0, ss.s + 2)))
        groups.setdefault(key, []).append(i)

    all_desc, all_src = [], []
    for key, ids in groups.items():
        ids = np.array(ids)
        gx, gy = cache.get(key)
        if key == "fixed":
            cx, cy = kp.xy[ids, 0], kp.xy[ids, 1]
            sig_or = np.full(len(ids), 8.0 / 4.5)       # orientation window radius 8 px
            spacing = np.ones(len(ids))
        elif ss is None:
            cx, cy = kp.xy[ids, 0], kp.xy[ids, 1]
            sig = kp.sigma[ids]
            sig_or = sig
            spacing = (cfg.magnification * sig * 4 / 16) if cfg.window == "scale" else np.ones(len(ids))
        else:
            cx, cy = kp.xy_oct[ids, 0], kp.xy_oct[ids, 1]
            sig = ss.sigma0 * 2.0 ** (kp.layer[ids] / ss.s)   # scale in octave pixels
            sig_or = sig
            spacing = (cfg.magnification * sig * 4 / 16) if cfg.window == "scale" else np.ones(len(ids))
        # orientation window is one size per group (layer scale): use the group median
        ori = _orientations(gx, gy, cx, cy, float(np.median(sig_or)), float(np.median(spacing)),
                            cfg.multi_orient, cfg.orient_lowe)
        if not ori:
            continue
        j = np.array([o[0] for o in ori])
        th = np.array([o[1] for o in ori])
        all_desc.append(_descriptors(gx, gy, cx[j], cy[j], th, spacing[j], cfg))
        all_src.append(ids[j])
    if not all_desc:
        return kp.subset(np.zeros(0, int)), np.zeros((0, 128), np.float32), np.zeros(0, int)
    src = np.concatenate(all_src)
    return kp.subset(src), np.concatenate(all_desc), src
