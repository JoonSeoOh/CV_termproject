"""The panorama pipeline, one function per step, and a config that experiments can override."""
from dataclasses import dataclass, field, replace
import glob
import os
import numpy as np
import cv2

from .filters import load_gray
from .detect import harris, sift_detect
from .describe import sift_describe, DescriptorConfig
from .match import match_ratio
from .homography import ransac_homography
from .warp import chain_homographies, compute_canvas, warp_inverse, warp_forward
from .blend import blend_all

# Final descriptor chosen by E1b (lecture baseline + the improvements kept by its acceptance rule)
FINAL_DESC = DescriptorConfig(window="scale", orient_lowe=True, trilinear=True, multi_orient=True)


@dataclass
class Config:
    detector: str = "sift"            # "sift" | "harris"
    sift_refine: bool = False
    sift_edge_r: float = None
    sift_upsample: bool = True        # E1b: doubling the input was kept (results/e1b/final_config.json)
    desc: DescriptorConfig = field(default_factory=lambda: FINAL_DESC)
    ratio: float = 0.75               # None = ratio test off
    ransac_iter: int = 2000
    tau: float = 8.0          # chosen by the E4 tau sweep on check points (3 px fits only the top band)
    refit: bool = True
    normalize: bool = True
    ref: str = "middle"               # "middle" | "first" | int
    warp: str = "inverse"             # "inverse" | "forward"
    interp: str = "bilinear"          # "bilinear" | "nearest"
    band: object = 50                 # 0 | int | "whole" | "feather"
    seed: int = 0

    def with_(self, **kw):
        return replace(self, **kw)


def list_frames(folder):
    return sorted(glob.glob(os.path.join(folder, "frame_*.jpg")) + glob.glob(os.path.join(folder, "frame_*.png")))


# ── step 1: detection ──
def detect(gray, cfg):
    if cfg.detector == "harris":
        return harris(gray), None
    return sift_detect(gray, refine=cfg.sift_refine, edge_r=cfg.sift_edge_r, upsample=cfg.sift_upsample)


# ── step 2: description ──
def describe(gray, kp, ss, cfg):
    kp, desc, _ = sift_describe(gray, kp, ss, cfg.desc)
    return kp, desc


def features(gray, cfg):
    kp, ss = detect(gray, cfg)
    return describe(gray, kp, ss, cfg)


# ── step 3: matching ──
def match(desc_a, desc_b, cfg):
    return match_ratio(desc_a, desc_b, cfg.ratio)[0]


# ── step 4: homography ──
def homography(kp_a, kp_b, matches, cfg, rng=None):
    p, q = kp_a.xy[matches[:, 0]], kp_b.xy[matches[:, 1]]
    rng = np.random.default_rng(cfg.seed) if rng is None else rng
    return ransac_homography(p, q, cfg.ransac_iter, cfg.tau, cfg.refit, cfg.normalize, rng)


def pairwise(frames_gray, cfg, feats=None):
    """H_pairs[i] maps frame i to frame i+1, with per-pair statistics."""
    feats = feats or [features(g, cfg) for g in frames_gray]
    H_pairs, stats = [], []
    for i in range(len(frames_gray) - 1):
        (ka, da), (kb, db) = feats[i], feats[i + 1]
        m = match(da, db, cfg)
        H, mask, info = homography(ka, kb, m, cfg)
        if H is None:
            raise RuntimeError(f"pair {i}-{i + 1}: no homography ({len(m)} matches)")
        info.update(pair=f"{i}-{i + 1}", kp_a=len(ka), kp_b=len(kb), matches=len(m))
        H_pairs.append(H)
        stats.append(info)
    return H_pairs, stats, feats


# ── step 5: chaining ──
def reference_index(n, ref):
    if ref == "middle":
        return (n - 1) // 2
    if ref == "first":
        return 0
    return int(ref)


def chain(H_pairs, cfg):
    n = len(H_pairs) + 1
    r = reference_index(n, cfg.ref)
    return chain_homographies(H_pairs, r), r


# ── step 6: warping ──
def warp_all(frames_color, H_to_ref, cfg, max_side=20000):
    sizes = [(f.shape[1], f.shape[0]) for f in frames_color]
    T, size, cinfo = compute_canvas(H_to_ref, sizes, max_side)
    warped, masks = [], []
    for f, H in zip(frames_color, H_to_ref):
        img = f.astype(np.float32)
        if cfg.warp == "inverse":
            w, m = warp_inverse(img, T @ H, size, cfg.interp)
        else:
            w, m = warp_forward(img, T @ H, size, cfg.interp)
        warped.append(w)
        masks.append(m)
    return warped, masks, T, size, cinfo


# ── step 7: blending ──
def blend(warped, masks, cfg):
    out, m, _ = blend_all(warped, masks, cfg.band)
    return np.clip(out, 0, 255).astype(np.uint8), m


def run_panorama(folder, cfg=Config()):
    paths = list_frames(folder)
    colors, grays = zip(*[load_gray(p) for p in paths])
    H_pairs, stats, feats = pairwise(grays, cfg)
    H_to_ref, r = chain(H_pairs, cfg)
    warped, masks, T, size, cinfo = warp_all(colors, H_to_ref, cfg)
    pano, m = blend(warped, masks, cfg)
    return {"panorama": pano, "mask": m, "H_pairs": H_pairs, "H_to_ref": H_to_ref, "ref": r,
            "T": T, "canvas": cinfo, "pair_stats": stats, "paths": paths, "warped": warped,
            "masks": masks, "colors": colors, "grays": grays, "feats": feats}


def save_image(path, img):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, img)
