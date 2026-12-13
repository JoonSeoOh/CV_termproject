"""Homography estimation: DLT (A h = 0) inside RANSAC.

Conventions: H maps points p of the first image to q of the second, q ~ H p.
"""
import numpy as np


def to_h(p):
    return np.c_[p, np.ones(len(p))]


def project(H, p):
    """Apply H to (N, 2) points; returns (N, 2). Points mapped to w <= 0 come back as nan."""
    q = to_h(np.asarray(p, np.float64)) @ H.T
    w = q[:, 2:3]
    out = q[:, :2] / np.where(np.abs(w) < 1e-12, np.nan, w)
    out[(w[:, 0] <= 0)] = np.nan
    return out


def normalize_points(p):
    """Hartley normalization: centroid to the origin, mean distance sqrt(2).

    Returns (T, p_normalized) with p_normalized = T p (in homogeneous coordinates).
    Hartley & Zisserman, Multiple View Geometry, 2nd ed., Alg. 4.2.
    """
    c = p.mean(0)
    d = np.sqrt(((p - c) ** 2).sum(1)).mean()
    s = np.sqrt(2) / d if d > 1e-12 else 1.0
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    return T, (p - c) * s


def dlt(p, q, normalize=True):
    """Homography from >= 4 correspondences by the direct linear transform.

    Builds the 2n x 9 matrix A of the lecture (slide 41) and takes h as the right singular vector
    of the smallest singular value, which is the eigenvector of A^T A with the smallest eigenvalue
    but avoids squaring the condition number.
    """
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    if normalize:
        Tp, p = normalize_points(p)
        Tq, q = normalize_points(q)
    n = len(p)
    A = np.zeros((2 * n, 9))
    x, y = p[:, 0], p[:, 1]
    xp, yp = q[:, 0], q[:, 1]
    A[0::2, 0], A[0::2, 1], A[0::2, 2] = x, y, 1
    A[0::2, 6], A[0::2, 7], A[0::2, 8] = -xp * x, -xp * y, -xp
    A[1::2, 3], A[1::2, 4], A[1::2, 5] = x, y, 1
    A[1::2, 6], A[1::2, 7], A[1::2, 8] = -yp * x, -yp * y, -yp
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3)
    if normalize:
        H = np.linalg.inv(Tq) @ H @ Tp
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H


def transfer_error(H, p, q):
    """Distance in the second image between H p and q (inf where H p is undefined)."""
    e = np.linalg.norm(project(H, p) - q, axis=1)
    return np.where(np.isfinite(e), e, np.inf)


def _degenerate(s):
    """True if any three of the four sample points are (nearly) collinear."""
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        a, b, c = s[i], s[j], s[k]
        if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 1.0:
            return True
    return False


def needed_iterations(w, conf=0.99, n=4):
    """RANSAC iterations to draw one all-inlier sample with probability conf, inlier ratio w."""
    if w <= 0:
        return np.inf
    if w >= 1:
        return 1
    return int(np.ceil(np.log(1 - conf) / np.log(1 - w ** n)))


def ransac_homography(p, q, n_iter=1000, tau=3.0, refit=True, normalize=True, rng=None,
                      adaptive=False, conf=0.99):
    """RANSAC with 4-point DLT samples.

    refit=True : after the loop, re-estimate H by DLT on all inliers of the best sample and
                 recount inliers (the best sample is not the best homography)
    adaptive   : stop once the iteration count reaches needed_iterations(best inlier ratio)
    Returns (H, inlier mask, info dict).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    n = len(p)
    info = {"iterations": 0, "first_best_iter": 0, "n_matches": n}
    if n < 4:
        return None, np.zeros(n, bool), info
    best_mask, best_cnt, best_H = None, -1, None
    limit = n_iter
    it = 0
    while it < limit:
        it += 1
        idx = rng.choice(n, 4, replace=False)
        if _degenerate(p[idx]) or _degenerate(q[idx]):
            continue
        H = dlt(p[idx], q[idx], normalize=normalize)
        mask = transfer_error(H, p, q) < tau
        cnt = int(mask.sum())
        if cnt > best_cnt:
            best_cnt, best_mask, best_H = cnt, mask, H
            info["first_best_iter"] = it
            if adaptive:
                limit = min(n_iter, max(needed_iterations(cnt / n, conf), 1))
    info["iterations"] = it
    if best_H is None:
        return None, np.zeros(n, bool), info
    info["inliers_sample_model"] = best_cnt
    H, mask = best_H, best_mask
    if refit and best_cnt >= 4:
        H = dlt(p[best_mask], q[best_mask], normalize=normalize)
        mask = transfer_error(H, p, q) < tau
    info["inliers"] = int(mask.sum())
    info["inlier_ratio"] = float(mask.mean())
    info["needed_iterations"] = needed_iterations(mask.mean(), conf)
    return H, mask, info
