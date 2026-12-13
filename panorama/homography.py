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


def dlt(p, q, normalize=True, dtype=np.float64):
    """Homography from >= 4 correspondences by the direct linear transform.

    Builds the 2n x 9 matrix A of the lecture (slide 41) and takes h as the right singular vector
    of the smallest singular value, which is the eigenvector of A^T A with the smallest eigenvalue
    but avoids squaring the condition number.
    dtype: precision of A and of the SVD (float32 only to show why normalization matters, extras).
    """
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    if normalize:
        Tp, p = normalize_points(p)
        Tq, q = normalize_points(q)
    p, q = p.astype(dtype), q.astype(dtype)
    n = len(p)
    A = np.zeros((2 * n, 9), dtype)
    x, y = p[:, 0], p[:, 1]
    xp, yp = q[:, 0], q[:, 1]
    A[0::2, 0], A[0::2, 1], A[0::2, 2] = x, y, 1
    A[0::2, 6], A[0::2, 7], A[0::2, 8] = -xp * x, -xp * y, -xp
    A[1::2, 3], A[1::2, 4], A[1::2, 5] = x, y, 1
    A[1::2, 6], A[1::2, 7], A[1::2, 8] = -yp * x, -yp * y, -yp
    _, _, Vt = np.linalg.svd(A)
    H = Vt[-1].reshape(3, 3).astype(np.float64)
    if normalize:
        H = np.linalg.inv(Tq) @ H @ Tp
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H


def transfer_error(H, p, q):
    """Distance in the second image between H p and q (inf where H p is undefined)."""
    e = np.linalg.norm(project(H, p) - q, axis=1)
    return np.where(np.isfinite(e), e, np.inf)


def _degenerate_batch(S):
    """S: (B, 4, 2). True where any three of the four points are (nearly) collinear."""
    bad = np.zeros(len(S), bool)
    for i, j, k in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        a, b, c = S[:, i], S[:, j], S[:, k]
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        bad |= np.abs(area) < 1.0
    return bad


def dlt_batch(P, Q, normalize=True):
    """DLT for a batch of 4-point samples, P, Q: (B, 4, 2) -> (B, 3, 3). Same maths as dlt()."""
    B = len(P)
    if normalize:
        cp, cq = P.mean(1, keepdims=True), Q.mean(1, keepdims=True)
        sp = np.sqrt(2) / np.maximum(np.sqrt(((P - cp) ** 2).sum(2)).mean(1), 1e-12)
        sq = np.sqrt(2) / np.maximum(np.sqrt(((Q - cq) ** 2).sum(2)).mean(1), 1e-12)
        P = (P - cp) * sp[:, None, None]
        Q = (Q - cq) * sq[:, None, None]
    x, y, xp, yp = P[..., 0], P[..., 1], Q[..., 0], Q[..., 1]
    A = np.zeros((B, 8, 9))
    A[:, 0::2, 0], A[:, 0::2, 1], A[:, 0::2, 2] = x, y, 1
    A[:, 0::2, 6], A[:, 0::2, 7], A[:, 0::2, 8] = -xp * x, -xp * y, -xp
    A[:, 1::2, 3], A[:, 1::2, 4], A[:, 1::2, 5] = x, y, 1
    A[:, 1::2, 6], A[:, 1::2, 7], A[:, 1::2, 8] = -yp * x, -yp * y, -yp
    _, _, Vt = np.linalg.svd(A)
    H = Vt[:, -1].reshape(B, 3, 3)
    if normalize:
        Tp = np.zeros((B, 3, 3)); Tq_inv = np.zeros((B, 3, 3))
        Tp[:, 0, 0] = Tp[:, 1, 1] = sp; Tp[:, 0, 2] = -sp * cp[:, 0, 0]; Tp[:, 1, 2] = -sp * cp[:, 0, 1]; Tp[:, 2, 2] = 1
        Tq_inv[:, 0, 0] = Tq_inv[:, 1, 1] = 1 / sq; Tq_inv[:, 0, 2] = cq[:, 0, 0]; Tq_inv[:, 1, 2] = cq[:, 0, 1]; Tq_inv[:, 2, 2] = 1
        H = Tq_inv @ H @ Tp
    d = H[:, 2:3, 2:3]
    return H / np.where(np.abs(d) < 1e-12, 1.0, d)


def needed_iterations(w, conf=0.99, n=4):
    """RANSAC iterations to draw one all-inlier sample with probability conf, inlier ratio w."""
    if w <= 0:
        return np.inf
    if w >= 1:
        return 1
    return int(np.ceil(np.log(1 - conf) / np.log(1 - w ** n)))


def ransac_homography(p, q, n_iter=1000, tau=3.0, refit=True, normalize=True, rng=None,
                      adaptive=False, conf=0.99, batch=256, skip_degenerate=True):
    """RANSAC with 4-point DLT samples (evaluated in batches; same result as one at a time).

    Each iteration draws 4 distinct matches, fits H by DLT, and counts matches whose transfer
    error |H p - q| is below tau. Degenerate (collinear) samples are counted but skipped.
    refit=True : after the loop, re-estimate H by DLT on all inliers of the best sample and
                 recount (the best sample is not the best homography)
    adaptive   : stop once the iteration count reaches needed_iterations(best inlier ratio)
    skip_degenerate=False : fit degenerate samples too (only for the extras experiment)
    Returns (H, inlier mask, info dict).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    p = np.asarray(p, np.float64)
    q = np.asarray(q, np.float64)
    n = len(p)
    info = {"iterations": 0, "first_best_iter": 0, "n_matches": n, "degenerate_samples": 0}
    if n < 4:
        return None, np.zeros(n, bool), info
    best_cnt, best_H, best_mask = -1, None, None
    limit, it = n_iter, 0
    ph = to_h(p)
    while it < limit:
        # adaptive: small batches, so the stopping point is not rounded up to a whole batch
        b = int(min(8 if adaptive else batch, limit - it))
        idx = np.argsort(rng.random((b, n)), axis=1)[:, :4] if n <= 64 else \
            np.array([rng.choice(n, 4, replace=False) for _ in range(b)])
        P, Q = p[idx], q[idx]
        degen = _degenerate_batch(P) | _degenerate_batch(Q)
        info["degenerate_samples"] += int(degen.sum())
        ok = ~degen if skip_degenerate else np.ones(b, bool)
        if ok.any():
            Hs = dlt_batch(P[ok], Q[ok], normalize)
            proj = np.einsum("bij,nj->bni", Hs, ph)
            w = proj[..., 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                err = np.linalg.norm(proj[..., :2] / w[..., None] - q[None], axis=2)
            err = np.where((w > 0) & np.isfinite(err), err, np.inf)
            masks = err < tau
            cnts = masks.sum(1)
            k = int(np.argmax(cnts))
            if cnts[k] > best_cnt:
                best_cnt, best_H, best_mask = int(cnts[k]), Hs[k], masks[k]
                info["first_best_iter"] = it + int(np.nonzero(ok)[0][k]) + 1
                if adaptive:
                    limit = min(n_iter, max(needed_iterations(best_cnt / n, conf), it + b))
        it += b
    info["iterations"] = it
    if best_H is None:
        return None, np.zeros(n, bool), info
    info["inliers_sample_model"] = best_cnt
    info["H_sample_model"] = best_H
    H, mask = best_H, best_mask
    if refit and best_cnt >= 4:
        H = dlt(p[best_mask], q[best_mask], normalize=normalize)
        mask = transfer_error(H, p, q) < tau
    info["inliers"] = int(mask.sum())
    info["inlier_ratio"] = float(mask.mean())
    info["needed_iterations"] = needed_iterations(mask.mean(), conf)
    return H, mask, info
