"""Key-point detection: Harris (fixed scale) and the SIFT detector (DoG extrema in scale space).

Both return a `Keypoints` record with positions in ORIGINAL image coordinates (pixel centres at
integers) plus what the descriptor needs: the octave, the layer and the position inside that
octave's images.
"""
from dataclasses import dataclass, field
import numpy as np

from .filters import gaussian_blur, sobel, max_filter, downsample2, upsample2


@dataclass
class Keypoints:
    xy: np.ndarray            # (N, 2) x, y in the original image
    sigma: np.ndarray         # (N,) scale in original pixels
    octave: np.ndarray        # (N,) int, index into ScaleSpace.gauss
    layer: np.ndarray         # (N,) float, layer inside the octave (fractional after refinement)
    xy_oct: np.ndarray        # (N, 2) position in the octave image
    response: np.ndarray      # (N,) |DoG| or Harris R

    def __len__(self):
        return len(self.xy)

    def subset(self, idx):
        return Keypoints(self.xy[idx], self.sigma[idx], self.octave[idx], self.layer[idx],
                         self.xy_oct[idx], self.response[idx])


@dataclass
class ScaleSpace:
    gauss: list               # gauss[o] : (s+3, H_o, W_o) Gaussian images of octave o
    dog: list                 # dog[o]   : (s+2, H_o, W_o)
    sigma0: float
    s: int
    first_octave: int         # -1 when the input was doubled, else 0
    layer_sigma: np.ndarray = field(default=None)   # sigma of each layer relative to its octave

    def octave_scale(self, o):
        """Size of one pixel of octave o, in original pixels."""
        return 2.0 ** (o + self.first_octave)


# ───────────────────────────── Harris ─────────────────────────────

def harris(gray, sigma_d=1.0, sigma_i=2.0, k=0.04, rel_thresh=0.01, nms_radius=4,
           max_points=3000, border=10, fixed_sigma=1.6):
    """Harris corners at one fixed scale.

    sigma_d : pre-smoothing before the derivatives; sigma_i : window that sums the structure tensor.
    R = det(M) - k trace(M)^2; keep local maxima above rel_thresh * max(R), strongest first.
    The descriptor treats every corner as a key-point of scale `fixed_sigma` in octave 0.
    """
    g = gaussian_blur(gray, sigma_d)
    gx, gy = sobel(g)
    sxx = gaussian_blur(gx * gx, sigma_i)
    syy = gaussian_blur(gy * gy, sigma_i)
    sxy = gaussian_blur(gx * gy, sigma_i)
    R = sxx * syy - sxy ** 2 - k * (sxx + syy) ** 2

    peak = (R == max_filter(R, nms_radius)) & (R > rel_thresh * R.max())
    peak[:border] = peak[-border:] = False
    peak[:, :border] = peak[:, -border:] = False
    ys, xs = np.nonzero(peak)
    order = np.argsort(-R[ys, xs])[:max_points]
    xs, ys = xs[order], ys[order]
    n = len(xs)
    xy = np.stack([xs, ys], 1).astype(np.float64)
    return Keypoints(xy=xy, sigma=np.full(n, fixed_sigma), octave=np.zeros(n, int),
                     layer=np.zeros(n), xy_oct=xy.copy(), response=R[ys, xs])


# ───────────────────────────── SIFT detector ─────────────────────────────

def build_scale_space(gray, n_octaves=4, s=3, sigma0=1.6, assumed_blur=0.5, upsample=False):
    """Gaussian scale space with s+3 images per octave and their differences (DoG).

    Layer i of every octave has blur sigma0 * 2^(i/s) in that octave's pixels. The next octave
    starts from layer s (blur 2 sigma0) taking every second pixel.
    """
    base = gray
    first = 0
    blur = assumed_blur
    if upsample:
        base = upsample2(gray)
        first = -1
        blur = 2 * assumed_blur
    base = gaussian_blur(base, np.sqrt(max(sigma0 ** 2 - blur ** 2, 0.01)))

    layer_sigma = sigma0 * 2.0 ** (np.arange(s + 3) / s)
    # incremental blur from layer i-1 to layer i
    inc = [np.sqrt(layer_sigma[i] ** 2 - layer_sigma[i - 1] ** 2) for i in range(1, s + 3)]

    gauss, dog = [], []
    img = base
    for o in range(n_octaves):
        if min(img.shape) < 16:
            break
        layers = [img]
        for i in range(1, s + 3):
            layers.append(gaussian_blur(layers[-1], inc[i - 1]))
        G = np.stack(layers)
        gauss.append(G)
        dog.append(G[1:] - G[:-1])
        img = downsample2(G[s])
    return ScaleSpace(gauss=gauss, dog=dog, sigma0=sigma0, s=s, first_octave=first,
                      layer_sigma=layer_sigma)


def _local_extrema_26(D, l):
    """Boolean map: D[l] is >= all 26 neighbours (max) or <= all of them (min)."""
    cube = D[l - 1:l + 2]
    mx = np.max(np.stack([max_filter(c, 1) for c in cube]), 0)
    mn = -np.max(np.stack([max_filter(-c, 1) for c in cube]), 0)
    c = D[l]
    return (c >= mx) | (c <= mn)


def _refine(D, o_shape, l, y, x, s, contrast_thresh, edge_r, max_iter=5):
    """Quadratic (Taylor) refinement of one extremum (Lowe 2004, Sec. 4 and 4.1).

    Returns (x, y, layer, value) or None when rejected (drifts away, low contrast, or edge-like).
    """
    H, W = o_shape
    for _ in range(max_iter):
        v = D[l, y, x]
        g = 0.5 * np.array([D[l, y, x + 1] - D[l, y, x - 1],
                            D[l, y + 1, x] - D[l, y - 1, x],
                            D[l + 1, y, x] - D[l - 1, y, x]])
        dxx = D[l, y, x + 1] + D[l, y, x - 1] - 2 * v
        dyy = D[l, y + 1, x] + D[l, y - 1, x] - 2 * v
        dss = D[l + 1, y, x] + D[l - 1, y, x] - 2 * v
        dxy = 0.25 * (D[l, y + 1, x + 1] - D[l, y + 1, x - 1] - D[l, y - 1, x + 1] + D[l, y - 1, x - 1])
        dxs = 0.25 * (D[l + 1, y, x + 1] - D[l + 1, y, x - 1] - D[l - 1, y, x + 1] + D[l - 1, y, x - 1])
        dys = 0.25 * (D[l + 1, y + 1, x] - D[l + 1, y - 1, x] - D[l - 1, y + 1, x] + D[l - 1, y - 1, x])
        Hm = np.array([[dxx, dxy, dxs], [dxy, dyy, dys], [dxs, dys, dss]])
        try:
            off = -np.linalg.solve(Hm, g)
        except np.linalg.LinAlgError:
            return None
        if np.all(np.abs(off) < 0.5):
            break
        x += int(np.rint(off[0]))
        y += int(np.rint(off[1]))
        l += int(np.rint(off[2]))
        if not (1 <= l <= s and 5 <= x < W - 5 and 5 <= y < H - 5):
            return None
    else:
        return None
    val = v + 0.5 * g @ off
    if abs(val) < contrast_thresh:
        return None
    if edge_r is not None:
        tr, det = dxx + dyy, dxx * dyy - dxy ** 2
        if det <= 0 or tr * tr * edge_r >= (edge_r + 1) ** 2 * det:
            return None
    return x + off[0], y + off[1], l + off[2], val


def sift_detect(gray, n_octaves=4, s=3, sigma0=1.6, contrast_thresh=0.03, upsample=False,
                refine=False, edge_r=None, border=5, max_points=None):
    """SIFT detector: 26-neighbour extrema of the DoG above a contrast threshold.

    Baseline (as in the lecture): integer positions, no edge test.
    refine=True : sub-pixel / sub-scale quadratic fit (Lowe 2004, Sec. 4)  [E1b option]
    edge_r=10   : reject edge responses with the Hessian ratio test (Sec. 4.1)  [E1b option]
    upsample    : double the input first (Sec. 3.3)  [E1b option]
    contrast_thresh is on |D| for an image in [0, 1].
    Returns (Keypoints, ScaleSpace).
    """
    ss = build_scale_space(gray, n_octaves, s, sigma0, upsample=upsample)
    pre = 0.5 * contrast_thresh if refine else contrast_thresh
    out = {k: [] for k in ("xy", "sigma", "octave", "layer", "xy_oct", "response")}
    for o, D in enumerate(ss.dog):
        _, H, W = D.shape
        step = ss.octave_scale(o)
        for l in range(1, s + 1):
            m = _local_extrema_26(D, l) & (np.abs(D[l]) > pre)
            m[:border] = m[-border:] = False
            m[:, :border] = m[:, -border:] = False
            ys, xs = np.nonzero(m)
            for y, x in zip(ys, xs):
                if refine or edge_r is not None:
                    if refine:
                        r = _refine(D, (H, W), l, int(y), int(x), s, contrast_thresh, edge_r)
                        if r is None:
                            continue
                        xo, yo, lo, val = r
                    else:
                        xo, yo, lo, val = float(x), float(y), float(l), D[l, y, x]
                        dxx = D[l, y, x + 1] + D[l, y, x - 1] - 2 * val
                        dyy = D[l, y + 1, x] + D[l, y - 1, x] - 2 * val
                        dxy = 0.25 * (D[l, y + 1, x + 1] - D[l, y + 1, x - 1]
                                      - D[l, y - 1, x + 1] + D[l, y - 1, x - 1])
                        tr, det = dxx + dyy, dxx * dyy - dxy ** 2
                        if det <= 0 or tr * tr * edge_r >= (edge_r + 1) ** 2 * det:
                            continue
                else:
                    xo, yo, lo, val = float(x), float(y), float(l), D[l, y, x]
                out["xy_oct"].append((xo, yo))
                out["xy"].append((xo * step, yo * step))
                out["sigma"].append(sigma0 * 2.0 ** (lo / s) * step)
                out["octave"].append(o)
                out["layer"].append(lo)
                out["response"].append(abs(val))
    kp = Keypoints(xy=np.array(out["xy"], dtype=np.float64).reshape(-1, 2),
                   sigma=np.array(out["sigma"], dtype=np.float64),
                   octave=np.array(out["octave"], dtype=int),
                   layer=np.array(out["layer"], dtype=np.float64),
                   xy_oct=np.array(out["xy_oct"], dtype=np.float64).reshape(-1, 2),
                   response=np.array(out["response"], dtype=np.float64))
    if max_points is not None and len(kp) > max_points:
        kp = kp.subset(np.argsort(-kp.response)[:max_points])
    return kp, ss
