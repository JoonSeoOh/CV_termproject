"""Chaining, canvas, and warping (inverse and forward).

H_pairs[i] maps frame i to frame i+1 (q ~ H p). chain_homographies turns them into H_to_ref[i],
mapping frame i into the reference frame; the canvas adds a translation so that every warped
frame has non-negative coordinates.
"""
import numpy as np

from .filters import sample_bilinear, sample_nearest


def chain_homographies(H_pairs, ref):
    """H_to_ref[i] = product of pairwise homographies from frame i to frame `ref`."""
    n = len(H_pairs) + 1
    H = [None] * n
    H[ref] = np.eye(3)
    for i in range(ref - 1, -1, -1):                 # left of the reference: i -> i+1 -> ... -> ref
        H[i] = H[i + 1] @ H_pairs[i]
        H[i] /= H[i][2, 2]
    for i in range(ref + 1, n):                      # right of it: i -> i-1 uses the inverse
        H[i] = H[i - 1] @ np.linalg.inv(H_pairs[i - 1])
        H[i] /= H[i][2, 2]
    return H


def frame_corners(w, h):
    return np.array([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]])


def project_h(H, p):
    """Homogeneous projection that also returns w (no nan masking)."""
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:3], q[:, 2]


def compute_canvas(H_to_ref, sizes, max_side=20000):
    """Bounding box of all warped frames.

    Returns (T, (W, H), info). T is the translation applied after H_to_ref. If a frame corner maps
    to w <= 0 (it lies beyond the line at infinity of the reference plane, i.e. more than 90 deg
    from the reference optical axis), the frame cannot be drawn on the plane: info["valid"] is
    False and the box is computed from the valid corners only, clipped to max_side.
    """
    pts, valid, bad = [], True, []
    for i, (H, (w, h)) in enumerate(zip(H_to_ref, sizes)):
        c, wc = project_h(H, frame_corners(w, h))
        if np.any(wc <= 0):
            valid = False
            bad.append(i)
        pts.append(c[wc > 0])
    pts = np.concatenate(pts)
    x0, y0 = np.floor(pts.min(0))
    x1, y1 = np.ceil(pts.max(0))
    clipped = False
    if x1 - x0 > max_side or y1 - y0 > max_side:
        clipped = True
        cx, cy = 0.0, 0.0
        x0, x1 = max(x0, cx - max_side / 2), min(x1, cx + max_side / 2)
        y0, y1 = max(y0, cy - max_side / 2), min(y1, cy + max_side / 2)
    T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]])
    size = (int(x1 - x0) + 1, int(y1 - y0) + 1)
    return T, size, {"valid": valid, "frames_beyond_infinity": bad, "clipped": clipped,
                     "width": size[0], "height": size[1]}


def _bbox(H, w, h, size):
    c, wc = project_h(H, frame_corners(w, h))
    W, Hh = size
    if np.any(wc <= 0):
        return 0, 0, W, Hh
    x0, y0 = np.clip(np.floor(c.min(0)).astype(int), 0, [W, Hh])
    x1, y1 = np.clip(np.ceil(c.max(0)).astype(int) + 1, 0, [W, Hh])
    return x0, y0, x1, y1


def footprint(H, w, h, size):
    """Canvas pixels whose inverse image falls inside the source frame (where a value belongs)."""
    W, Hh = size
    mask = np.zeros((Hh, W), bool)
    x0, y0, x1, y1 = _bbox(H, w, h, size)
    if x1 <= x0 or y1 <= y0:
        return mask
    ys, xs = np.mgrid[y0:y1, x0:x1]
    src, ws = project_h(np.linalg.inv(H), np.c_[xs.ravel(), ys.ravel()].astype(np.float64))
    ok = (ws > 0) & (src[:, 0] >= -0.5) & (src[:, 0] < w - 0.5) & (src[:, 1] >= -0.5) & (src[:, 1] < h - 0.5)
    mask[y0:y1, x0:x1] = ok.reshape(ys.shape)
    return mask


def warp_inverse(img, H, size, interp="bilinear"):
    """Inverse warping: for each canvas pixel, sample the source at H^-1 (x, y).

    img: (h, w, C) float. Returns (warped (Hc, Wc, C) float32, mask of pixels with a value).
    """
    h, w = img.shape[:2]
    W, Hh = size
    out = np.zeros((Hh, W, img.shape[2]), np.float32)
    mask = np.zeros((Hh, W), bool)
    x0, y0, x1, y1 = _bbox(H, w, h, size)
    if x1 <= x0 or y1 <= y0:
        return out, mask
    ys, xs = np.mgrid[y0:y1, x0:x1]
    src, ws = project_h(np.linalg.inv(H), np.c_[xs.ravel(), ys.ravel()].astype(np.float64))
    sx, sy = src[:, 0], src[:, 1]
    if interp == "bilinear":
        v, ok = sample_bilinear(img, sx, sy)
    else:
        v, ok = sample_nearest(img, sx, sy)
    ok &= ws > 0
    out[y0:y1, x0:x1] = np.where(ok[:, None], v, 0).reshape(ys.shape + (img.shape[2],))
    mask[y0:y1, x0:x1] = ok.reshape(ys.shape)
    return out, mask


def warp_forward(img, H, size, interp="nearest"):
    """Forward warping: send every source pixel to H (x, y) on the canvas.

    nearest  : the value goes to the nearest canvas pixel (overlaps: averaged)
    bilinear : the value is splatted to the 4 surrounding canvas pixels with bilinear weights
               (lecture slide 31), then each canvas pixel is divided by its total weight
    Canvas pixels inside the frame's footprint that receive nothing are holes.
    Returns (warped float32, mask of pixels that received a value).
    """
    h, w = img.shape[:2]
    W, Hh = size
    C = img.shape[2]
    ys, xs = np.mgrid[0:h, 0:w]
    dst, wd = project_h(H, np.c_[xs.ravel(), ys.ravel()].astype(np.float64))
    vals = img.reshape(-1, C).astype(np.float64)
    good = wd > 0
    dst, vals = dst[good], vals[good]
    acc = np.zeros((Hh * W, C))
    wsum = np.zeros(Hh * W)
    if interp == "nearest":
        xi, yi = np.rint(dst[:, 0]).astype(np.int64), np.rint(dst[:, 1]).astype(np.int64)
        ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < Hh)
        lin = yi[ok] * W + xi[ok]
        for c in range(C):
            np.add.at(acc[:, c], lin, vals[ok, c])
        np.add.at(wsum, lin, 1.0)
    else:
        x0, y0 = np.floor(dst[:, 0]).astype(np.int64), np.floor(dst[:, 1]).astype(np.int64)
        fx, fy = dst[:, 0] - x0, dst[:, 1] - y0
        for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                           (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            xi, yi = x0 + dx, y0 + dy
            ok = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < Hh) & (wt > 1e-6)
            lin = yi[ok] * W + xi[ok]
            for c in range(C):
                np.add.at(acc[:, c], lin, vals[ok, c] * wt[ok])
            np.add.at(wsum, lin, wt[ok])
    mask = wsum > 0
    out = np.zeros((Hh * W, C), np.float32)
    out[mask] = (acc[mask] / wsum[mask, None]).astype(np.float32)
    return out.reshape(Hh, W, C), mask.reshape(Hh, W)


def area_stretch(H, w, h):
    """Area of the warped frame polygon divided by the frame area (inf if beyond infinity)."""
    c, wc = project_h(H, frame_corners(w, h))
    if np.any(wc <= 0):
        return np.inf
    x, y = c[:, 0], c[:, 1]
    a = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return a / (w * h)
