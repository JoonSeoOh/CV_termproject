"""Two experiments that are not in the E1a-E9 list.

verify : cross-check of our implementation against OpenCV (allowed only for this purpose by the
         handout): matching, RANSAC homography, least-squares refit, inverse warping, and the OpenCV
         SIFT detector/descriptor and cv2.Stitcher as reference points.
extras : the techniques added beyond the lecture (handout 2.4, third question), each switched off
         on our data to show what happens without it.
"""
import os
import time
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from panorama.homography import ransac_homography, dlt, project, normalize_points, transfer_error
from panorama.warp import compute_canvas, warp_inverse, footprint, frame_corners
from panorama.pipeline import Config, features, match, pairwise, chain, run_panorama, save_image
from .comparison import (outdir, save_table, save_json, load_frames, load_checkpoints, reproj_error,
                          SET1, SET2)


def _grid(w=1280, h=720, nx=17, ny=10):
    xs, ys = np.meshgrid(np.linspace(0, w - 1, nx), np.linspace(0, h - 1, ny))
    return np.c_[xs.ravel(), ys.ravel()]


def _h_diff(Ha, Hb, w=1280, h=720):
    """Mean and max distance between where two homographies send a grid over the frame."""
    g = _grid(w, h)
    d = np.linalg.norm(project(Ha, g) - project(Hb, g), axis=1)
    return float(np.nanmean(d)), float(np.nanmax(d))


# ───────────────────────── verify ─────────────────────────

def verify(ratio=0.75):
    """Our steps vs OpenCV on the same inputs (Set 1, 3 adjacent pairs, final configuration)."""
    d = outdir("verify")
    paths, colors, grays = load_frames(SET1)
    cfg = Config()
    cps = load_checkpoints("set1")
    feats = [features(g, cfg) for g in grays]
    bf = cv2.BFMatcher(cv2.NORM_L2)
    sift_cv = cv2.SIFT_create()
    rows = []
    for i in range(len(grays) - 1):
        (ka, da), (kb, db) = feats[i], feats[i + 1]
        key = f"{i}-{i + 1}"
        cp = cps[key] if cps and key in cps else None
        # 1) matching: our ratio-test NN vs cv2.BFMatcher.knnMatch on the same descriptors
        m = match(da, db, cfg)
        knn = bf.knnMatch(da.astype(np.float32), db.astype(np.float32), k=2)
        m_cv = {(a.queryIdx, a.trainIdx) for a, b in knn if a.distance < ratio * b.distance}
        m_ours = {tuple(x) for x in m.tolist()}
        p, q = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
        # 2) RANSAC: ours vs cv2.findHomography(RANSAC) with the same matches, tau and iterations
        H, inl, _ = ransac_homography(p, q, cfg.ransac_iter, cfg.tau, rng=np.random.default_rng(cfg.seed))
        cv2.setRNGSeed(0)
        H_cv, mask_cv = cv2.findHomography(p, q, cv2.RANSAC, cfg.tau, maxIters=cfg.ransac_iter, confidence=0.999)
        inl_cv = mask_cv.ravel().astype(bool)
        # 3) least squares on the same inlier set: our normalized DLT vs cv2.findHomography(method=0)
        H_ls = dlt(p[inl], q[inl])
        H_ls_cv, _ = cv2.findHomography(p[inl], q[inl], 0)
        # 4) reference detector: OpenCV SIFT keypoints+descriptors, then OUR matching and RANSAC
        ga = (grays[i] * 255).astype(np.uint8); gb = (grays[i + 1] * 255).astype(np.uint8)
        kpa, dsa = sift_cv.detectAndCompute(ga, None); kpb, dsb = sift_cv.detectAndCompute(gb, None)
        m2 = match(dsa.astype(np.float32), dsb.astype(np.float32), cfg)
        pa = np.array([k.pt for k in kpa])[m2[:, 0]]; pb = np.array([k.pt for k in kpb])[m2[:, 1]]
        H_s, inl_s, _ = ransac_homography(pa, pb, cfg.ransac_iter, cfg.tau, rng=np.random.default_rng(cfg.seed))
        r = {"pair": key,
             "matches_ours": len(m_ours), "matches_cv2_bf": len(m_cv),
             "matches_identical": len(m_ours & m_cv),
             "inliers_ours": int(inl.sum()), "inliers_cv2_ransac": int(inl_cv.sum()),
             "inlier_overlap": int((inl & inl_cv).sum()),
             "ransac_H_diff_mean_px": _h_diff(H, H_cv)[0], "ransac_H_diff_max_px": _h_diff(H, H_cv)[1],
             "ls_H_diff_mean_px": _h_diff(H_ls, H_ls_cv)[0], "ls_H_diff_max_px": _h_diff(H_ls, H_ls_cv)[1],
             "cv2sift_keypoints": f"{len(kpa)}/{len(kpb)}", "cv2sift_inliers": int(inl_s.sum()),
             "ours_keypoints": f"{len(ka)}/{len(kb)}"}
        if cp is not None:
            r.update(cp_err_ours=reproj_error(H, cp), cp_err_cv2_ransac=reproj_error(H_cv, cp),
                     cp_err_cv2sift_pipeline=reproj_error(H_s, cp))
        rows.append(r)
    save_table(d, rows, "pairs")

    # 5) inverse warping: ours vs cv2.warpPerspective with the same canvas homographies
    res = run_panorama(SET1, cfg)
    T, size = res["T"], (res["panorama"].shape[1], res["panorama"].shape[0])
    wrows, diff_vis = [], None
    for k, (c, H) in enumerate(zip(res["colors"], res["H_to_ref"])):
        Hc = T @ H
        img = c.astype(np.float32)
        for interp, flag in (("bilinear", cv2.INTER_LINEAR), ("nearest", cv2.INTER_NEAREST)):
            ours, m_o = warp_inverse(img, Hc, size, interp)
            cvw = cv2.warpPerspective(img, Hc, size, flags=flag, borderMode=cv2.BORDER_CONSTANT)
            m_c = cv2.warpPerspective(np.ones(c.shape[:2], np.uint8), Hc, size, flags=cv2.INTER_NEAREST) > 0
            both = m_o & m_c
            # compare away from the frame border (one pixel), where the two border rules differ
            inner = cv2.erode(both.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            diff = np.abs(ours - cvw).max(2)
            # classify the pixels that differ by more than one grey level, by their source position:
            # exactly on a .5 tie (nearest rounding rule) or in the outer half-pixel band of the frame
            # (we clamp to the edge pixel, OpenCV mixes in the black border)
            ys, xs = np.nonzero(inner & (diff > 1))
            src = np.linalg.inv(Hc) @ np.c_[xs, ys, np.ones(len(xs))].T
            src = (src[:2] / src[2]).T
            h, w = c.shape[:2]
            tie = (np.abs(np.abs(src - np.floor(src)) - 0.5) < 1e-3).any(1)
            band = (src[:, 0] < 0) | (src[:, 0] > w - 1) | (src[:, 1] < 0) | (src[:, 1] > h - 1)
            wrows.append({"frame": k, "interp": interp, "pixels_compared": int(inner.sum()),
                          "mean_abs_diff": float(diff[inner].mean()),
                          "p99_abs_diff": float(np.percentile(diff[inner], 99)),
                          "max_abs_diff": float(diff[inner].max()),
                          "pixels_diff_gt1": int(len(xs)),
                          "of_which_half_tie": int(tie.sum()), "of_which_border_band": int((band & ~tie).sum()),
                          "unexplained": int((~tie & ~band).sum()),
                          "mask_disagree_px": int((m_o ^ m_c).sum())})
            if k == len(res["colors"]) - 1 and interp == "bilinear":
                diff_vis = np.where(inner, diff, np.nan)
    save_table(d, wrows, "warp")

    # 6) OpenCV's whole stitcher, only as a visual reference (spherical warp, bundle adjustment,
    #    exposure compensation, multi-band blending): what a phone-style panorama does differently
    st_rows = []
    for name, folder in (("set1", SET1), ("set2", SET2)):
        _, cols, _ = load_frames(folder)
        t0 = time.time()
        status, pano = cv2.Stitcher_create(cv2.Stitcher_PANORAMA).stitch(list(cols))
        st_rows.append({"set": name, "status": int(status), "ok": status == cv2.Stitcher_OK,
                        "size": f"{pano.shape[1]}x{pano.shape[0]}" if status == cv2.Stitcher_OK else "",
                        "time_s": time.time() - t0})
        if status == cv2.Stitcher_OK:
            save_image(os.path.join(d, f"cv2_stitcher_{name}.jpg"), pano)
    save_table(d, st_rows, "stitcher")

    # figure: check-point error per pair (ours / cv2 RANSAC / cv2 SIFT + our matching+RANSAC),
    # and the per-pixel warp difference of the most stretched frame
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    if "cp_err_ours" in rows[0]:
        x = np.arange(len(rows))
        for j, (kk, lab) in enumerate((("cp_err_ours", "ours"), ("cp_err_cv2_ransac", "cv2.findHomography RANSAC"),
                                       ("cp_err_cv2sift_pipeline", "cv2 SIFT + our match/RANSAC"))):
            ax[0].bar(x + (j - 1) * 0.27, [r[kk] for r in rows], 0.27, label=lab)
        ax[0].set_xticks(x, [r["pair"] for r in rows]); ax[0].set_ylabel("check-point error [px]")
        ax[0].legend(fontsize=8); ax[0].set_title("homography: ours vs OpenCV")
    im = ax[1].imshow(diff_vis, cmap="magma", vmin=0, vmax=5)
    ax[1].set_title("|ours - cv2.warpPerspective|, frame 3 bilinear (black = identical)"); ax[1].set_axis_off()
    fig.colorbar(im, ax=ax[1], fraction=0.025, label="0-255 levels (clipped at 5)")
    fig.tight_layout(); fig.savefig(os.path.join(d, "verify.png"), dpi=150); plt.close(fig)
    return rows


# ───────────────────────── extras ─────────────────────────

def _dlt_eig(p, q, normalize, dtype):
    """DLT the way the lecture writes it: eigenvector of A^T A with the smallest eigenvalue
    (squares the condition number). Only for the normalization check."""
    if normalize:
        Tp, p = normalize_points(p); Tq, q = normalize_points(q)
    p, q = p.astype(dtype), q.astype(dtype)
    A = np.zeros((2 * len(p), 9), dtype)
    x, y, xp, yp = p[:, 0], p[:, 1], q[:, 0], q[:, 1]
    A[0::2, :3] = np.c_[x, y, np.ones_like(x)]; A[0::2, 6:] = -np.c_[xp * x, xp * y, xp]
    A[1::2, 3:6] = np.c_[x, y, np.ones_like(x)]; A[1::2, 6:] = -np.c_[yp * x, yp * y, yp]
    _, V = np.linalg.eigh(A.T @ A)
    H = V[:, 0].reshape(3, 3).astype(np.float64)
    if normalize:
        H = np.linalg.inv(Tq) @ H @ Tp
    return H / H[2, 2]


def extras(seeds=10):
    """Each technique added beyond the lecture, switched off: what breaks."""
    d = outdir("extras")
    paths, colors, grays = load_frames(SET1)
    cfg = Config()
    cps = load_checkpoints("set1")
    H_pairs, stats, feats = pairwise(grays, cfg)
    rows = []

    # (1) Hartley normalization (hint 1). Condition number of A on the inlier set, and the DLT
    #     solved in float32, where the bad conditioning shows up as error.
    for i in range(len(grays) - 1):
        (ka, da), (kb, db) = feats[i], feats[i + 1]
        m = match(da, db, cfg)
        p, q = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
        H, inl, _ = ransac_homography(p, q, cfg.ransac_iter, cfg.tau, rng=np.random.default_rng(cfg.seed))
        cp = cps[f"{i}-{i + 1}"] if cps else None
        for norm in (False, True):
            pp, qq = p[inl], q[inl]
            if norm:
                pp = normalize_points(pp)[1]; qq = normalize_points(qq)[1]
            A = np.zeros((2 * len(pp), 9))
            x, y, xp, yp = pp[:, 0], pp[:, 1], qq[:, 0], qq[:, 1]
            A[0::2, :3] = np.c_[x, y, np.ones_like(x)]; A[0::2, 6:] = -np.c_[xp * x, xp * y, xp]
            A[1::2, 3:6] = np.c_[x, y, np.ones_like(x)]; A[1::2, 6:] = -np.c_[yp * x, yp * y, yp]
            s = np.linalg.svd(A, compute_uv=False)
            # the same A with every column scaled to unit length: if this is small, the bad
            # conditioning comes only from the column scales (pixel units), not from the geometry
            s_eq = np.linalg.svd(A / np.linalg.norm(A, axis=0), compute_uv=False)
            r = {"item": "normalization", "pair": f"{i}-{i + 1}", "setting": "on" if norm else "off",
                 "cond_A_s1_over_s8": float(s[0] / s[7]),
                 "cond_column_equilibrated": float(s_eq[0] / s_eq[7]),
                 "col_scale_max_over_min": float(np.abs(A).max(0).max() / np.abs(A).max(0).min())}
            if cp is not None:
                r["cp_err_float64"] = reproj_error(dlt(p[inl], q[inl], norm), cp)
                r["cp_err_float32"] = reproj_error(dlt(p[inl], q[inl], norm, np.float32), cp)
                r["cp_err_eig_AtA_float32"] = reproj_error(_dlt_eig(p[inl], q[inl], norm, np.float32), cp)
            rows.append(r)

    # (2) refit on all inliers (hint 2): 4-point model vs refit, 10 seeds
    # (3) degenerate-sample check: samples skipped, and the result with the check off
    for i in range(len(grays) - 1):
        (ka, da), (kb, db) = feats[i], feats[i + 1]
        m = match(da, db, cfg)
        p, q = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
        cp = cps[f"{i}-{i + 1}"] if cps else None
        e4p, eref, dg, eoff, inl_on, inl_off = [], [], [], [], [], []
        for s in range(seeds):
            H, inl, info = ransac_homography(p, q, cfg.ransac_iter, cfg.tau, rng=np.random.default_rng(s))
            H2, inl2, info2 = ransac_homography(p, q, cfg.ransac_iter, cfg.tau, rng=np.random.default_rng(s),
                                                skip_degenerate=False)
            dg.append(info["degenerate_samples"]); inl_on.append(int(inl.sum())); inl_off.append(int(inl2.sum()))
            if cp is not None:
                e4p.append(reproj_error(info["H_sample_model"], cp)); eref.append(reproj_error(H, cp))
                eoff.append(reproj_error(H2, cp))
        rows.append({"item": "refit", "pair": f"{i}-{i + 1}", "setting": "off (4-point model)",
                     "cp_err_mean": float(np.mean(e4p)) if e4p else None, "cp_err_std": float(np.std(e4p)) if e4p else None})
        rows.append({"item": "refit", "pair": f"{i}-{i + 1}", "setting": "on",
                     "cp_err_mean": float(np.mean(eref)) if eref else None, "cp_err_std": float(np.std(eref)) if eref else None})
        rows.append({"item": "degenerate check", "pair": f"{i}-{i + 1}", "setting": "on vs off",
                     "degenerate_samples_per_2000": float(np.mean(dg)),
                     "inliers_on": float(np.mean(inl_on)), "inliers_off": float(np.mean(inl_off)),
                     "cp_err_on": float(np.mean(eref)) if eref else None, "cp_err_off": float(np.mean(eoff)) if eoff else None})
    # what a degenerate sample does: three collinear points -> A has rank < 8, H is not unique
    rng = np.random.default_rng(0)
    P = np.array([[100, 100], [300, 300], [500, 500], [200, 600]], float)
    Q = P + rng.normal(0, 0.5, P.shape) + [30, 5]
    H_bad = dlt(P, Q)
    rows.append({"item": "degenerate check", "pair": "synthetic (3 of 4 points collinear)", "setting": "DLT on it",
                 "det_H": float(np.linalg.det(H_bad)),
                 "note": "rank-deficient A: the sample does not define a homography"})

    # (4) w <= 0 check (points beyond the line at infinity), first frame as reference (E8 case)
    H_to_ref, _ = chain(H_pairs, Config(ref="first"))
    sizes = [(c.shape[1], c.shape[0]) for c in colors]
    _, size_ok, info_ok = compute_canvas(H_to_ref, sizes)
    c = frame_corners(*sizes[-1])
    ph = (H_to_ref[-1] @ np.c_[c, np.ones(4)].T).T
    naive = ph[:, :2] / ph[:, 2:3]                          # plain division, no sign test
    allc = np.vstack([(lambda q: q[:, :2] / q[:, 2:3])((H @ np.c_[frame_corners(*s), np.ones(4)].T).T)
                      for H, s in zip(H_to_ref, sizes)])
    poly_area = 0.5 * float(np.sum(naive[:, 0] * np.roll(naive[:, 1], -1) - np.roll(naive[:, 0], -1) * naive[:, 1]))
    rows.append({"item": "w<=0 check", "pair": "first-frame reference", "setting": "on",
                 "canvas": f"{size_ok[0]}x{size_ok[1]}", "valid": info_ok["valid"],
                 "frames_beyond_infinity": str(info_ok["frames_beyond_infinity"]), "last_frame_w": str(np.round(ph[:, 2], 3).tolist())})
    rows.append({"item": "w<=0 check", "pair": "first-frame reference", "setting": "off (plain division)",
                 "canvas": f"{allc[:, 0].max() - allc[:, 0].min():.0f}x{allc[:, 1].max() - allc[:, 1].min():.0f}",
                 "last_frame_corners_x": str(np.round(naive[:, 0]).tolist()),
                 "last_frame_signed_area": poly_area,
                 "note": "corners with w<0 land on the wrong side (mirrored); the box is meaningless"})

    # (5) half-pixel border of bilinear sampling (AI error #2): holes in the final Set 1 canvas
    H_to_ref, r = chain(H_pairs, cfg)
    T, size, _ = compute_canvas(H_to_ref, sizes)
    for hp in (True, False):
        holes, fp_tot = 0, 0
        for col, H in zip(colors, H_to_ref):
            _, mk = warp_inverse(col.astype(np.float32), T @ H, size, "bilinear", half_pixel=hp)
            fp = footprint(T @ H, col.shape[1], col.shape[0], size)
            holes += int((fp & ~mk).sum()); fp_tot += int(fp.sum())
        rows.append({"item": "half-pixel border", "pair": "set1 panorama", "setting": "on" if hp else "off",
                     "holes": holes, "hole_pct": 100.0 * holes / fp_tot})

    # (6) canvas translation T: without it everything left of / above the reference origin is lost
    union = np.zeros((size[1], size[0]), bool)
    for col, H in zip(colors, H_to_ref):
        union |= footprint(T @ H, col.shape[1], col.shape[0], size)
    tx, ty = int(round(T[0, 2])), int(round(T[1, 2]))
    lost = union.copy(); lost[ty:, tx:] = False
    rows.append({"item": "canvas translation", "pair": "set1 panorama", "setting": "off (canvas starts at ref origin)",
                 "offset": f"({tx}, {ty})", "content_lost_pct": 100.0 * lost.sum() / union.sum(),
                 "frames_affected": "frame 0 (left of ref) and the top of every frame"})
    save_table(d, rows)

    # figure: (a) conditioning, (b) refit vs 4-point, (c) holes with / without half-pixel rule
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    nr = [r for r in rows if r["item"] == "normalization"]
    pairs = sorted({r["pair"] for r in nr})
    x = np.arange(len(pairs))
    for j, st in enumerate(("off", "on")):
        ax[0].bar(x + (j - 0.5) * 0.4, [next(r["cond_A_s1_over_s8"] for r in nr if r["pair"] == pp and r["setting"] == st)
                                        for pp in pairs], 0.4, label=f"normalization {st}")
    ax[0].set_yscale("log"); ax[0].set_xticks(x, pairs); ax[0].set_title("condition number of A (s1/s8)"); ax[0].legend(fontsize=8)
    rf = [r for r in rows if r["item"] == "refit"]
    if rf[0].get("cp_err_mean") is not None:
        for j, st in enumerate(("off (4-point model)", "on")):
            v = [next(r for r in rf if r["pair"] == pp and r["setting"] == st) for pp in pairs]
            ax[1].bar(x + (j - 0.5) * 0.4, [r["cp_err_mean"] for r in v], 0.4, yerr=[r["cp_err_std"] for r in v],
                      label="4-point model" if j == 0 else "refit on all inliers", capsize=3)
        ax[1].set_xticks(x, pairs); ax[1].set_ylabel("check-point error [px]"); ax[1].legend(fontsize=8)
        ax[1].set_title(f"refit vs 4-point ({seeds} seeds)")
    hp = [r for r in rows if r["item"] == "half-pixel border"]
    ax[2].bar(["half-pixel rule on", "off (first version)"], [r["holes"] for r in hp], color=["tab:green", "tab:red"])
    ax[2].set_title("holes in the inverse+bilinear canvas")
    fig.tight_layout(); fig.savefig(os.path.join(d, "extras.png"), dpi=150); plt.close(fig)
    return rows


CHECKS = {"verify": verify, "extras": extras}
