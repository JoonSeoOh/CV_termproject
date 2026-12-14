"""Comparison experiments E1a-E9 (handout 2.3). Each function writes results/<exp>/ (table.csv, stats.json, figures)."""
import csv
import json
import os
import time
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from panorama.filters import load_gray
from panorama.detect import harris, sift_detect
from panorama.describe import sift_describe, BASELINE
from panorama.match import match_ratio
from panorama.homography import ransac_homography, project, transfer_error, needed_iterations, dlt
from panorama.warp import (chain_homographies, compute_canvas, warp_inverse, warp_forward, footprint,
                   area_stretch, project_h, frame_corners)
from panorama.blend import blend_all, alpha_map, _row_extent
from panorama.pipeline import (Config, FINAL_DESC, list_frames, features, match, pairwise, run_panorama,
                       warp_all, blend, chain, save_image)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
SET1 = os.path.join(DATA, "set1_frames")
SET2 = os.path.join(DATA, "set2_frames")


# ───────────────────────── helpers ─────────────────────────

def outdir(name):
    d = os.path.join(RES, name)
    os.makedirs(d, exist_ok=True)
    return d


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not isinstance(v, np.ndarray) or v.size <= 9}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def save_table(d, rows, name="table"):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(d, f"{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print_table(rows, keys)


def print_table(rows, keys=None):
    keys = keys or list(rows[0].keys())
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join(fmt(r.get(k, "")) for k in keys) + " |")


def save_json(d, obj, name="stats"):
    with open(os.path.join(d, f"{name}.json"), "w") as f:
        json.dump(_clean(obj), f, indent=1)


def load_frames(folder):
    paths = list_frames(folder)
    colors, grays = zip(*[load_gray(p) for p in paths])
    return paths, list(colors), list(grays)


def draw_matches(ca, cb, pa, pb, inl=None, max_lines=300, scale=0.5):
    h = max(ca.shape[0], cb.shape[0])
    canvas = np.zeros((h, ca.shape[1] + cb.shape[1], 3), np.uint8)
    canvas[:ca.shape[0], :ca.shape[1]] = ca
    canvas[:cb.shape[0], ca.shape[1]:] = cb
    rng = np.random.default_rng(0)
    sel = rng.permutation(len(pa))[:max_lines]
    for i in sel:
        col = (0, 200, 0) if inl is None or inl[i] else (0, 0, 255)
        a = tuple(np.round(pa[i]).astype(int))
        b = tuple(np.round(pb[i] + [ca.shape[1], 0]).astype(int))
        cv2.line(canvas, a, b, col, 1, cv2.LINE_AA)
        cv2.circle(canvas, a, 3, col, 1)
        cv2.circle(canvas, b, 3, col, 1)
    return cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def load_checkpoints(name):
    p = os.path.join(DATA, f"checkpoints_{name}.json")
    if not os.path.exists(p):
        return None
    return {k: np.array(v, np.float64) for k, v in json.load(open(p)).items()}


def reproj_error(H, cp):
    """Mean distance between H (x, y) and the marked (x', y') (handout definition)."""
    return float(np.mean(np.linalg.norm(project(H, cp[:, :2]) - cp[:, 2:], axis=1)))


# ───────────────────────── E1a / E1b ─────────────────────────

def _test_pairs(gray_u8):
    from test_pairs import downscaled_copy, rotated_copy, FACTORS, ANGLES
    return ([(f"down {f}x", downscaled_copy(gray_u8, f)) for f in FACTORS],
            [(f"rot {a}", rotated_copy(gray_u8, a)) for a in ANGLES])


def _feat(gray, detector, desc_cfg, refine=False, edge_r=None, upsample=False):
    if detector == "harris":
        kp, ss = harris(gray), None
    else:
        kp, ss = sift_detect(gray, refine=refine, edge_r=edge_r, upsample=upsample)
    kp, d, _ = sift_describe(gray, kp, ss, desc_cfg)
    return kp, d


def e1a(ratio=0.75):
    """Harris (fixed scale) vs SIFT detector (final E1b detector: input doubled), both with the final descriptor."""
    from test_pairs import correct_matches
    d = outdir("e1a")
    paths, colors, grays = load_frames(SET1)
    rows = []
    # adjacent frames: no exact ground truth. One reference homography per pair, the same for both
    # detectors (the final pipeline's H), and a match is correct if it agrees with it within tau.
    # The detector's own RANSAC inliers are reported too, but they let each detector grade itself.
    cfg = Config()
    H_ref, _, _ = pairwise(grays, cfg)
    for det in ("harris", "sift"):
        feats = [_feat(g, det, FINAL_DESC, upsample=(det == "sift")) for g in grays]
        for i in range(len(grays) - 1):
            (ka, da), (kb, db) = feats[i], feats[i + 1]
            m, _ = match_ratio(da, db, ratio)
            p, q = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
            H, inl, info = ransac_homography(p, q, cfg.ransac_iter, cfg.tau)
            ok = transfer_error(H_ref[i], p, q) < cfg.tau
            rows.append({"detector": det, "pair": f"adjacent {i}-{i + 1}", "keypoints": f"{len(ka)}/{len(kb)}",
                         "matches": len(m), "correct": int(ok.sum()), "precision": float(ok.mean()),
                         "own_ransac_inliers": int(inl.sum()),
                         "note": f"correct = within {cfg.tau:g} px of the reference H (final pipeline)"})
    # downscaled copies of the middle frame: ground truth from test_pairs.py
    u8 = (grays[1] * 255).round().astype(np.uint8)
    downs, _ = _test_pairs(u8)
    for det in ("harris", "sift"):
        ka, da = _feat(grays[1], det, FINAL_DESC, upsample=(det == "sift"))
        for name, (img, T) in downs:
            kb, db = _feat(img.astype(np.float64) / 255, det, FINAL_DESC, upsample=(det == "sift"))
            m, _ = match_ratio(da, db, ratio)
            ok = correct_matches(ka.xy, kb.xy, m, T)
            rows.append({"detector": det, "pair": name, "keypoints": f"{len(ka)}/{len(kb)}", "matches": len(m),
                         "correct": int(ok.sum()), "precision": float(ok.mean()) if len(ok) else 0.0,
                         "note": "test_pairs.correct_matches (2 px)"})
    save_table(d, rows)
    # figure: correct matches per pair
    labels = [r["pair"] for r in rows if r["detector"] == "sift"]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for k, det in enumerate(("harris", "sift")):
        v = [r["correct"] for r in rows if r["detector"] == det]
        pr = [r["precision"] for r in rows if r["detector"] == det]
        ax[0].bar(x + (k - 0.5) * 0.4, v, 0.4, label=det)
        ax[1].bar(x + (k - 0.5) * 0.4, pr, 0.4, label=det)
    for a, t in zip(ax, ("correct matches", "precision")):
        a.set_xticks(x, labels, rotation=30, ha="right"); a.set_title(t); a.legend()
    fig.tight_layout(); fig.savefig(os.path.join(d, "e1a_bars.png"), dpi=150); plt.close(fig)
    # figure: Harris vs SIFT matches on the 2x copy
    for det in ("harris", "sift"):
        ka, da = _feat(grays[1], det, FINAL_DESC, upsample=(det == "sift"))
        img, T = downs[1][1]
        kb, db = _feat(img.astype(np.float64) / 255, det, FINAL_DESC, upsample=(det == "sift"))
        m, _ = match_ratio(da, db, ratio)
        ok = correct_matches(ka.xy, kb.xy, m, T)
        cimg = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        cv2.imwrite(os.path.join(d, f"matches_down2x_{det}.jpg"),
                    draw_matches(colors[1], cimg, ka.xy[m[:, 0]], kb.xy[m[:, 1]], ok, 200))
    return rows


E1B_CANDIDATES = [
    # (name, kind, change, failure that motivated it)
    ("scale window", "desc", {"window": "scale"},
     "1.5x and 3x copies fail: the 16x16 window of the octave image covers a different region when the scale falls between octaves"),
    ("bilinear sampling", "desc", {"interp": True},
     "a rotated grid sampled with nearest pixels jitters by up to half a pixel"),
    ("Lowe orientation window", "desc", {"orient_lowe": True},
     "15 deg copies: orientation from an axis-aligned square depends on the rotation itself (corners enter/leave)"),
    ("Gaussian weighting", "desc", {"gauss_weight": True},
     "gradients at the window border jump in and out of the window under small shifts"),
    ("trilinear binning", "desc", {"trilinear": True},
     "15 deg copies: a gradient near a cell or bin boundary flips to the neighbouring bin"),
    ("multiple orientations", "desc", {"multi_orient": True},
     "key-points with two similar histogram peaks get different dominant orientations in the two images"),
    ("clip 0.2", "desc", {"clip": 0.2},
     "large gradient magnitudes dominate the descriptor (Lowe: non-linear illumination)"),
    ("RootSIFT", "desc", {"rootsift": True},
     "Euclidean distance is dominated by large bins (Arandjelovic & Zisserman 2012)"),
    ("sub-pixel refinement", "det", {"refine": True},
     "3x copy: integer DoG positions are off by up to 2^o / 2 px in the original, beyond the 2 px tolerance"),
    ("edge rejection r=10", "det", {"edge_r": 10.0},
     "many DoG extrema lie on edges and are poorly localized along them"),
    ("double the input", "det", {"upsample": True},
     "the 3x copy has few key-points at small scales"),
]


def e1b(ratio=0.75):
    """Start from the lecture descriptor, add improvements one at a time, then ablate."""
    from test_pairs import correct_matches
    d = outdir("e1b")
    paths, colors, grays = load_frames(SET1)
    g = grays[1]
    u8 = (g * 255).round().astype(np.uint8)
    downs, rots = _test_pairs(u8)
    pairs = downs + rots
    det_cache = {}

    def evaluate(desc_cfg, det_kw):
        key = tuple(sorted(det_kw.items()))
        res = []
        if key not in det_cache:
            det_cache[key] = {"orig": sift_detect(g, **det_kw)}
            for name, (img, T) in pairs:
                det_cache[key][name] = sift_detect(img.astype(np.float64) / 255, **det_kw)
        kp, ss = det_cache[key]["orig"]
        ka, da, _ = sift_describe(g, kp, ss, desc_cfg)
        for name, (img, T) in pairs:
            kp2, ss2 = det_cache[key][name]
            kb, db, _ = sift_describe(img.astype(np.float64) / 255, kp2, ss2, desc_cfg)
            m, _ = match_ratio(da, db, ratio)
            ok = correct_matches(ka.xy, kb.xy, m, T)
            res.append((int(ok.sum()), float(ok.mean()) if len(ok) else 0.0))
        return res

    def row(step, accepted, res, why=""):
        r = {"step": step, "accepted": accepted}
        for (name, _), (c, p) in zip(pairs, res):
            r[f"{name} correct"] = c
            r[f"{name} prec"] = p
        r["total correct"] = sum(c for c, _ in res)
        r["mean prec"] = float(np.mean([p for _, p in res]))
        r["motivating failure"] = why
        return r

    desc_cfg, det_kw = BASELINE, {}
    cur = evaluate(desc_cfg, det_kw)
    rows = [row("lecture baseline", "-", cur)]
    accepted = []
    # acceptance rule (fixed before running): keep a change if the total number of correct matches
    # rises by at least 2 % and the mean precision does not drop by more than 2 points
    for name, kind, change, why in E1B_CANDIDATES:
        c_desc = desc_cfg.with_(**change) if kind == "desc" else desc_cfg
        c_det = {**det_kw, **change} if kind == "det" else det_kw
        res = evaluate(c_desc, c_det)
        tot0, tot1 = sum(c for c, _ in cur), sum(c for c, _ in res)
        p0, p1 = np.mean([p for _, p in cur]), np.mean([p for _, p in res])
        ok = tot1 >= 1.02 * tot0 and p1 >= p0 - 0.02
        rows.append(row("+ " + name, "yes" if ok else "no", res, why))
        if ok:
            desc_cfg, det_kw, cur = c_desc, c_det, res
            accepted.append((name, kind, change))
    save_table(d, rows, "steps")
    # ablation: remove each accepted improvement from the final version
    abl = [row("final", "-", cur)]
    from panorama.describe import DescriptorConfig
    defaults = DescriptorConfig()
    for name, kind, change in accepted:
        if kind == "desc":
            back = {k: getattr(defaults, k) for k in change}
            res = evaluate(desc_cfg.with_(**back), det_kw)
        else:
            res = evaluate(desc_cfg, {k: v for k, v in det_kw.items() if k not in change})
        abl.append(row("final - " + name, "-", res))
    save_table(d, abl, "ablation")
    save_json(d, {"final_descriptor": desc_cfg.__dict__, "final_detector": det_kw,
                  "accepted": [a[0] for a in accepted], "ratio": ratio,
                  "acceptance_rule": "total correct +2% and mean precision >= previous - 0.02"}, "final_config")
    # figure: correct matches per test pair across the steps
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    names = [n for n, _ in pairs]
    for k, r in enumerate(rows):
        style = "-o" if r["accepted"] in ("-", "yes") else ":x"
        ax[0].plot(names, [r[f"{n} correct"] for n in names], style, label=r["step"], alpha=0.8)
    ax[0].set_title("E1b: correct matches (solid = kept, dotted = rejected)")
    ax[0].legend(fontsize=7, ncol=2)
    ax[1].barh([r["step"] for r in abl], [r["total correct"] for r in abl], color="tab:blue")
    ax2 = ax[1].twiny()
    ax2.plot([r["mean prec"] for r in abl], [r["step"] for r in abl], "ro")
    ax[1].set_xlabel("total correct (bars)"); ax2.set_xlabel("mean precision (dots)", color="r")
    ax[1].invert_yaxis()
    fig.tight_layout(); fig.savefig(os.path.join(d, "e1b.png"), dpi=150); plt.close(fig)
    return rows, abl


# ───────────────────────── E2 ─────────────────────────

def e2(ratios=(None, 0.6, 0.75, 0.9), n_iter=20000, tau=None, seeds=10):
    """Ratio test: matches, inlier ratio, RANSAC iterations needed (theory and measured)."""
    tau = Config().tau if tau is None else tau
    d = outdir("e2")
    paths, colors, grays = load_frames(SET1)
    cfg = Config()
    feats = [features(g, cfg) for g in grays]
    rows = []
    for r in ratios:
        for i in range(len(grays) - 1):
            (ka, da), (kb, db) = feats[i], feats[i + 1]
            m, _ = match_ratio(da, db, r)
            p, q = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
            H, inl, info = ransac_homography(p, q, n_iter, tau, rng=np.random.default_rng(0))
            # measured: iterations until the best sample (of a long run) is first reached, over seeds
            first = [ransac_homography(p, q, 3000, tau, refit=False, rng=np.random.default_rng(s))[2]["first_best_iter"]
                     for s in range(seeds)]
            adapt = [ransac_homography(p, q, n_iter, tau, adaptive=True, rng=np.random.default_rng(s))[2]["iterations"]
                     for s in range(seeds)]
            rows.append({"ratio": "off" if r is None else r, "pair": f"{i}-{i + 1}", "matches": len(m),
                         "inliers": int(inl.sum()), "inlier_ratio": float(inl.mean()),
                         "N_needed_p99": info["needed_iterations"],
                         "adaptive_iters_mean": float(np.mean(adapt)),
                         "first_best_iter_mean": float(np.mean(first))})
            if i == 0:
                cv2.imwrite(os.path.join(d, f"matches_ratio_{'off' if r is None else r}.jpg"),
                            draw_matches(colors[0], colors[1], p, q, inl, 300))
    save_table(d, rows)
    # summary per ratio
    summ = []
    for r in ratios:
        rs = [x for x in rows if x["ratio"] == ("off" if r is None else r)]
        summ.append({"ratio": rs[0]["ratio"], "matches": float(np.mean([x["matches"] for x in rs])),
                     "inliers": float(np.mean([x["inliers"] for x in rs])),
                     "inlier_ratio": float(np.mean([x["inlier_ratio"] for x in rs])),
                     "N_needed_p99": float(np.mean([x["N_needed_p99"] for x in rs])),
                     "adaptive_iters": float(np.mean([x["adaptive_iters_mean"] for x in rs]))})
    save_table(d, summ, "summary")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    lab = [str(s["ratio"]) for s in summ]
    ax[0].bar(lab, [s["matches"] for s in summ], label="matches")
    ax[0].bar(lab, [s["inliers"] for s in summ], label="inliers")
    ax[0].legend(); ax[0].set_title("matches / inliers (mean of 3 pairs)")
    ax[1].bar(lab, [s["inlier_ratio"] for s in summ]); ax[1].set_title("inlier ratio")
    ax[2].bar(lab, [s["N_needed_p99"] for s in summ]); ax[2].set_yscale("log")
    ax[2].set_title("RANSAC iterations needed (p=0.99)")
    for a in ax:
        a.set_xlabel("ratio threshold")
    fig.tight_layout(); fig.savefig(os.path.join(d, "e2.png"), dpi=150); plt.close(fig)
    return rows


# ───────────────────────── E3 ─────────────────────────

def e3(seeds=10, n_iter=2000, tau=None):
    """4-point model vs refit on all inliers, with and without normalization: check-point error."""
    tau = Config().tau if tau is None else tau
    d = outdir("e3")
    cps = load_checkpoints("set1")
    if not cps:
        print("E3 needs data/checkpoints_set1.json: run  python tools/mark_checkpoints.py set1")
        return None
    paths, colors, grays = load_frames(SET1)
    cfg = Config()
    feats = [features(g, cfg) for g in grays]
    rows, examples = [], {}
    for key, cp in sorted(cps.items()):
        i, j = map(int, key.split("-"))
        (ka, da), (kb, db) = feats[i], feats[j]
        m = match(da, db, cfg)
        p, q = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
        for norm in (False, True):
            # CHECKPOINT_GUIDE.md: points 1-3 are on the far background, points 4-5 on near objects
            far, near = cp[:3], cp[3:]
            errs = {m: {"all": [], "far": [], "near": []} for m in ("4-point", "refit")}
            for s in range(seeds):
                H, inl, info = ransac_homography(p, q, n_iter, tau, refit=True, normalize=norm,
                                                 rng=np.random.default_rng(s))
                for model, Hm in (("4-point", info["H_sample_model"]), ("refit", H)):
                    errs[model]["all"].append(reproj_error(Hm, cp))
                    errs[model]["far"].append(reproj_error(Hm, far))
                    if len(near):
                        errs[model]["near"].append(reproj_error(Hm, near))
                if s == 0:
                    examples[(key, norm)] = (info["H_sample_model"], H)
            for model in ("4-point", "refit"):
                e = errs[model]
                rows.append({"pair": key, "model": model, "normalized": norm,
                             "error_mean_px": float(np.mean(e["all"])), "error_std_px": float(np.std(e["all"])),
                             "far_error_px": float(np.mean(e["far"])),
                             "near_error_px": float(np.mean(e["near"])) if e["near"] else None,
                             "n_points": len(cp)})
    save_table(d, rows)
    summ = []
    for model in ("4-point", "refit"):
        for norm in (False, True):
            rs = [r for r in rows if r["model"] == model and r["normalized"] == norm]
            summ.append({"model": model, "normalized": norm,
                         "mean_error_px": float(np.mean([r["error_mean_px"] for r in rs])),
                         "mean_std_px": float(np.mean([r["error_std_px"] for r in rs])),
                         "far_error_px": float(np.mean([r["far_error_px"] for r in rs])),
                         "near_error_px": float(np.mean([r["near_error_px"] for r in rs if r["near_error_px"] is not None]))
                         if any(r["near_error_px"] is not None for r in rs) else None})
    save_table(d, summ, "summary")
    fig, ax = plt.subplots(figsize=(6, 4))
    lab = [f"{s['model']}\n{'norm' if s['normalized'] else 'raw'}" for s in summ]
    ax.bar(lab, [s["mean_error_px"] for s in summ], yerr=[s["mean_std_px"] for s in summ], capsize=4)
    ax.set_ylabel("check-point reprojection error (px)"); ax.set_title("E3 (mean over pairs, 10 seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(d, "e3.png"), dpi=150); plt.close(fig)
    # figure: projected check points on the second frame of the first pair
    key = sorted(cps)[0]
    i, j = map(int, key.split("-"))
    img = colors[j].copy()
    Hs, Hr = examples[(key, True)]
    for (x, y, xp, yp) in cps[key]:
        cv2.circle(img, (int(round(xp)), int(round(yp))), 8, (0, 255, 0), 2)
        for H, col in ((Hs, (0, 0, 255)), (Hr, (255, 0, 0))):
            u = project(H, np.array([[x, y]]))[0]
            if np.all(np.isfinite(u)):
                cv2.drawMarker(img, (int(round(u[0])), int(round(u[1]))), col, cv2.MARKER_CROSS, 14, 2)
    cv2.putText(img, "green: marked, red: 4-point model, blue: refit", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.imwrite(os.path.join(d, f"checkpoints_{key}.jpg"), img)
    return rows


# ───────────────────────── E4 ─────────────────────────

def e4(iters=(20, 100, 500), taus=(1.0, 3.0, 10.0), runs=10):
    """RANSAC iterations x threshold: inliers and their variance over 10 runs."""
    d = outdir("e4")
    paths, colors, grays = load_frames(SET1)
    cfg = Config()
    feats = [features(g, cfg) for g in grays]
    cps = load_checkpoints("set1")
    rows = []
    for i in range(len(grays) - 1):
        (ka, da), (kb, db) = feats[i], feats[i + 1]
        m = match(da, db, cfg)
        p, q = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
        for n in iters:
            for t in taus:
                inl, inl3, err, far, near = [], [], [], [], []
                for s in range(runs):
                    H, mask, info = ransac_homography(p, q, n, t, refit=True, rng=np.random.default_rng(100 + s))
                    inl.append(int(mask.sum()))
                    inl3.append(int((transfer_error(H, p, q) < 3.0).sum()))
                    if cps and f"{i}-{i + 1}" in cps:
                        cp = cps[f"{i}-{i + 1}"]
                        err.append(reproj_error(H, cp))
                        far.append(reproj_error(H, cp[:3]))
                        near.append(reproj_error(H, cp[3:]))
                r = {"pair": f"{i}-{i + 1}", "iterations": n, "tau": t, "matches": len(m),
                     "inliers_mean": float(np.mean(inl)), "inliers_var": float(np.var(inl)),
                     "inliers_at_3px_mean": float(np.mean(inl3)), "inliers_at_3px_var": float(np.var(inl3))}
                if err:
                    r["checkpoint_err_mean"] = float(np.mean(err))
                    r["checkpoint_err_std"] = float(np.std(err))
                    r["far_err_mean"] = float(np.mean(far))
                    r["near_err_mean"] = float(np.mean(near))
                rows.append(r)
    save_table(d, rows)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, key, title in ((ax[0], "inliers_mean", "mean inliers (own tau)"), (ax[1], "inliers_var", "variance over 10 runs")):
        M = np.array([[np.mean([r[key] for r in rows if r["iterations"] == n and r["tau"] == t]) for t in taus] for n in iters])
        im = a.imshow(M, cmap="viridis")
        a.set_xticks(range(len(taus)), [f"tau={t:g}" for t in taus]); a.set_yticks(range(len(iters)), [f"{n} it" for n in iters])
        for (y, x), v in np.ndenumerate(M):
            a.text(x, y, f"{v:.1f}", ha="center", va="center", color="w")
        a.set_title(title + " (mean of pairs)")
        fig.colorbar(im, ax=a)
    fig.tight_layout(); fig.savefig(os.path.join(d, "e4.png"), dpi=150); plt.close(fig)
    if cps:
        _e4_tau_sweep(d, feats, cps, cfg)
    return rows


TAU_SWEEP = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0)


def _e4_tau_sweep(d, feats, cps, cfg, taus=TAU_SWEEP, n_iter=2000, seeds=5):
    """Finer tau sweep scored on the check points, split far (#1-3) / near (#4-5).
    This is what chose the final tau (pipeline.Config.tau)."""
    rows = []
    for t in taus:
        r = {"tau": t}
        far_all, near_all, inl_all = [], [], []
        for i in range(len(feats) - 1):
            (ka, da), (kb, db) = feats[i], feats[i + 1]
            m = match(da, db, cfg)
            p, q = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
            cp = cps[f"{i}-{i + 1}"]
            far, near, inl, low = [], [], [], []
            for s in range(seeds):
                H, mask, _ = ransac_homography(p, q, n_iter, t, rng=np.random.default_rng(s))
                far.append(reproj_error(H, cp[:3])); near.append(reproj_error(H, cp[3:]))
                inl.append(int(mask.sum())); low.append(float(np.mean(p[mask, 1] > 450)))
            r[f"{i}-{i + 1}_far"] = float(np.mean(far)); r[f"{i}-{i + 1}_near"] = float(np.mean(near))
            r[f"{i}-{i + 1}_inlier_frac_y>450"] = float(np.mean(low))
            far_all.append(np.mean(far)); near_all.append(np.mean(near)); inl_all.append(np.mean(inl))
        r["far_mean"] = float(np.mean(far_all)); r["near_mean"] = float(np.mean(near_all))
        r["all5_mean"] = float((3 * r["far_mean"] + 2 * r["near_mean"]) / 5)
        r["inliers_mean"] = float(np.mean(inl_all))
        rows.append(r)
    save_table(d, rows, "tau_sweep")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for key, lab in (("far_mean", "far (#1-3)"), ("near_mean", "near (#4-5)"), ("all5_mean", "all 5")):
        ax.plot(taus, [r[key] for r in rows], "o-", label=lab)
    ax.axvline(cfg.tau, color="gray", ls="--", lw=1, label=f"chosen tau={cfg.tau:g}")
    ax.set_xlabel("RANSAC tau [px]"); ax.set_ylabel("check-point error [px]"); ax.set_xscale("log")
    ax.set_xticks(taus, [f"{t:g}" for t in taus]); ax.legend(); ax.set_title("tau sweep, Set 1 (3 pairs x 5 seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(d, "e4_tau_sweep.png"), dpi=150); plt.close(fig)


# ───────────────────────── E5 ─────────────────────────

def e5():
    """Forward vs inverse, nearest vs bilinear: holes inside each warped frame's footprint."""
    d = outdir("e5")
    paths, colors, grays = load_frames(SET1)
    cfg = Config()
    H_pairs, _, _ = pairwise(grays, cfg)
    H_to_ref, r = chain(H_pairs, cfg)
    sizes = [(c.shape[1], c.shape[0]) for c in colors]
    T, size, _ = compute_canvas(H_to_ref, sizes)
    rows, crops = [], {}
    for warp in ("forward", "inverse"):
        for interp in ("nearest", "bilinear"):
            tot_h, tot_f, t0 = 0, 0, time.time()
            for k, (c, H) in enumerate(zip(colors, H_to_ref)):
                Hc = T @ H
                fn = warp_forward if warp == "forward" else warp_inverse
                img, mask = fn(c.astype(np.float32), Hc, size, interp)
                fp = footprint(Hc, c.shape[1], c.shape[0], size)
                holes = int((fp & ~mask).sum())
                tot_h += holes; tot_f += int(fp.sum())
                rows.append({"warp": warp, "interp": interp, "frame": k, "is_ref": k == r,
                             "area_stretch": area_stretch(H, *sizes[k]), "footprint_px": int(fp.sum()),
                             "holes": holes, "hole_pct": 100.0 * holes / max(fp.sum(), 1)})
                if k == len(colors) - 1:
                    vis = np.clip(img, 0, 255).astype(np.uint8)
                    vis[fp & ~mask] = (255, 0, 255)
                    crops[(warp, interp)] = (vis, fp)
            rows.append({"warp": warp, "interp": interp, "frame": "all", "holes": tot_h,
                         "hole_pct": 100.0 * tot_h / tot_f, "time_s": time.time() - t0})
    save_table(d, rows)
    # figure: a crop of the most stretched frame for the four combinations (holes in magenta)
    vis, fp = crops[("inverse", "bilinear")]
    ys, xs = np.nonzero(fp)
    cx, cy = int(np.percentile(xs, 90)), int(np.median(ys))
    tiles = []
    for key in (("forward", "nearest"), ("forward", "bilinear"), ("inverse", "nearest"), ("inverse", "bilinear")):
        v = crops[key][0][max(cy - 150, 0):cy + 150, max(cx - 200, 0):cx + 200].copy()
        v = cv2.resize(v, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        cv2.putText(v, f"{key[0]} + {key[1]}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
        tiles.append(v)
    hmin = min(t.shape[0] for t in tiles); wmin = min(t.shape[1] for t in tiles)
    tiles = [t[:hmin, :wmin] for t in tiles]
    cv2.imwrite(os.path.join(d, "e5_crops.jpg"), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    return rows


# ───────────────────────── E6 ─────────────────────────

def _seam_metrics(I1, m1, I2, m2, out, band):
    """Seam visibility and ghosting on the overlap of the composite I1 and the new frame I2.

    seam_jump : mean |out(x_mid+1) - out(x_mid-1)| along the seam (middle of each overlap row)
                minus the same difference measured in I1 and I2 (the image's own gradient there),
                averaged over channels; > 0 means a step that the scene does not have
    ghosting  : mean over the overlap of 4 a (1 - a) |I1 - I2|: how much of two misaligned or
                differently exposed frames is mixed into the output (0 for a hard seam)
    """
    ov = m1 & m2
    first, last = _row_extent(ov)
    rows_ = np.nonzero((first >= 1) & (last - first > 4))[0]
    mid = ((first[rows_] + last[rows_]) // 2).astype(int)
    lft, rgt = mid - 1, mid + 1
    g = lambda I: np.abs(I[rows_, rgt].astype(np.float64) - I[rows_, lft]).mean()
    jump = g(out) - 0.5 * (g(I1) + g(I2))
    left_is_1 = True
    a = alpha_map(m1, m2, band, left_is_1)
    if (m1 & ~m2).any() and (m2 & ~m1).any():
        if np.nonzero(m1 & ~m2)[1].mean() > np.nonzero(m2 & ~m1)[1].mean():
            a = alpha_map(m1, m2, band, False)
    diff = np.abs(I1.astype(np.float64) - I2).mean(2)
    ghost = float((4 * a * (1 - a) * diff)[ov].mean())
    return float(jump), ghost, float(diff[ov].mean())


def e6(bands=(0, 10, 50, 200, "feather", "whole")):
    """Blending band widths: seam visibility and ghosting."""
    d = outdir("e6")
    paths, colors, grays = load_frames(SET1)
    cfg = Config()
    H_pairs, _, _ = pairwise(grays, cfg)
    H_to_ref, r = chain(H_pairs, cfg)
    warped, masks, T, size, _ = warp_all(colors, H_to_ref, cfg)
    rows, panos = [], {}
    for b in bands:
        out, m = warped[0].copy(), masks[0].copy()
        jumps, ghosts, diffs = [], [], []
        from panorama.blend import blend_pair
        for i in range(1, len(warped)):
            new, m_new, _ = blend_pair(out, m, warped[i], masks[i], b)
            j, gh, df = _seam_metrics(out, m, warped[i], masks[i], new, b)
            jumps.append(j); ghosts.append(gh); diffs.append(df)
            out, m = new, m_new
        panos[b] = np.clip(out, 0, 255).astype(np.uint8)
        rows.append({"band": b, "seam_jump": float(np.mean(jumps)), "ghosting": float(np.mean(ghosts)),
                     "overlap_mean_absdiff": float(np.mean(diffs))})
        save_image(os.path.join(d, f"panorama_band_{b}.jpg"), panos[b])
    save_table(d, rows)
    # figure: the same crop (around the seam between frames 0 and 1) for every band
    ov = masks[0] & masks[1]
    ys, xs = np.nonzero(ov)
    cx, cy = int(np.median(xs)), int(np.percentile(ys, 60))
    tiles = []
    for b in bands:
        v = panos[b][max(cy - 220, 0):cy + 220, max(cx - 300, 0):cx + 300].copy()
        cv2.putText(v, f"band {b}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 3)
        tiles.append(v)
    hmin = min(t.shape[0] for t in tiles); wmin = min(t.shape[1] for t in tiles)
    tiles = [t[:hmin, :wmin] for t in tiles]
    cv2.imwrite(os.path.join(d, "e6_crops.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]))
    return rows


# ───────────────────────── E7 ─────────────────────────

E7_REF_SRC, E7_LAST_SRC = 180, 300


def e7(intervals=(5, 15, 30, 60)):
    """Frame interval: inliers per pair, accumulated error at the last frame (src 300 -> ref src 180)."""
    d = outdir("e7")
    cps = load_checkpoints("e7")
    cfg = Config()
    rows = []
    direct = None
    for n in intervals:
        folder = os.path.join(DATA, f"set1_every{n}")
        paths = list_frames(folder)
        a, b = E7_REF_SRC // n, E7_LAST_SRC // n
        sub = paths[a:b + 1]
        colors, grays = zip(*[load_gray(p) for p in sub])
        H_pairs, stats, feats = pairwise(list(grays), cfg)
        # H from the last frame back to the reference: inverse of the chain ref -> ... -> last
        H_ref_to_last = np.eye(3)
        for H in H_pairs:
            H_ref_to_last = H @ H_ref_to_last
        H_last_to_ref = np.linalg.inv(H_ref_to_last)
        H_last_to_ref /= H_last_to_ref[2, 2]
        if direct is None:     # direct estimate between the two end frames, for a second view of drift
            fa, fb = features(grays[-1], cfg), features(grays[0], cfg)
            m = match(fa[1], fb[1], cfg)
            direct, _, _ = ransac_homography(fa[0].xy[m[:, 0]], fb[0].xy[m[:, 1]], 5000, cfg.tau)
        c = frame_corners(1280, 720)
        r = {"interval": n, "pairs_chained": len(H_pairs),
             "inliers_per_pair_mean": float(np.mean([s["inliers"] for s in stats])),
             "inliers_per_pair_min": int(np.min([s["inliers"] for s in stats])),
             "inlier_ratio_mean": float(np.mean([s["inlier_ratio"] for s in stats])),
             "corner_dev_vs_direct_px": float(np.mean(np.linalg.norm(project(H_last_to_ref, c) - project(direct, c), axis=1)))}
        if cps and "300-180" in cps:
            r["checkpoint_err_last_px"] = reproj_error(H_last_to_ref, cps["300-180"])
            r["far_err_last_px"] = reproj_error(H_last_to_ref, cps["300-180"][:3])
            r["near_err_last_px"] = reproj_error(H_last_to_ref, cps["300-180"][3:])
            r["direct_H_far_err_px"] = reproj_error(direct, cps["300-180"][:3])
            r["direct_H_near_err_px"] = reproj_error(direct, cps["300-180"][3:])
        rows.append(r)
    save_table(d, rows)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(rows))
    labels = [f"{r['interval']}\n({r['pairs_chained']} H)" for r in rows]
    ax[0].plot(x, [r["inliers_per_pair_mean"] for r in rows], "-o"); ax[0].set_title("inliers per pair (mean)")
    if "far_err_last_px" in rows[0]:
        ax[1].plot(x, [r["far_err_last_px"] for r in rows], "-o", color="tab:blue", label="far points (#1-3)")
        ax[1].plot(x, [r["near_err_last_px"] for r in rows], "-o", color="tab:red", label="near points (#4-5)")
        ax[1].axhline(rows[0]["direct_H_far_err_px"], color="tab:blue", ls="--", lw=1, label="direct H 300->180, far")
        ax[1].axhline(rows[0]["direct_H_near_err_px"], color="tab:red", ls="--", lw=1, label="direct H 300->180, near")
        ax[1].set_ylabel("check-point error [px]"); ax[1].legend(fontsize=8); ax[1].set_ylim(bottom=0)
        ax[1].set_title("accumulated error at the last frame (src 300 -> 180)")
    else:
        ax[1].plot(x, [r["corner_dev_vs_direct_px"] for r in rows], "-o", color="tab:red")
        ax[1].set_title("accumulated error at the last frame (vs direct H, corners)")
    for a in ax:
        a.set_xlabel("frame interval (homographies chained)"); a.set_xticks(x, labels)
    fig.tight_layout(); fig.savefig(os.path.join(d, "e7.png"), dpi=150); plt.close(fig)
    if not cps:
        print("E7: check-point error needs data/checkpoints_e7.json (python tools/mark_checkpoints.py e7)")
    return rows


# ───────────────────────── E8 ─────────────────────────

def e8():
    """Reference frame: first vs middle (and every other choice): area stretch, canvas size."""
    d = outdir("e8")
    paths, colors, grays = load_frames(SET1)
    cfg = Config()
    H_pairs, _, _ = pairwise(grays, cfg)
    sizes = [(c.shape[1], c.shape[0]) for c in colors]
    rows = []
    for ref in range(len(colors)):
        H_to_ref = chain_homographies(H_pairs, ref)
        T, size, cinfo = compute_canvas(H_to_ref, sizes)
        st = [area_stretch(H, *s) for H, s in zip(H_to_ref, sizes)]
        name = "first" if ref == 0 else ("middle" if ref == (len(colors) - 1) // 2 else f"frame {ref}")
        rows.append({"reference": name, "ref_index": ref, "canvas_w": cinfo["width"], "canvas_h": cinfo["height"],
                     "canvas_Mpx": cinfo["width"] * cinfo["height"] / 1e6, "valid": cinfo["valid"],
                     "frames_beyond_infinity": str(cinfo["frames_beyond_infinity"]),
                     **{f"stretch_f{k}": float(v) for k, v in enumerate(st)},
                     "max_stretch": float(np.max(st))})
        # draw the outlines of every warped frame (valid corners only), scaled to 1600 px wide
        sc = 1600 / max(cinfo["width"], 1)
        canvas = np.zeros((max(int(cinfo["height"] * sc), 50), 1600, 3), np.uint8)
        for k, (H, s) in enumerate(zip(H_to_ref, sizes)):
            c, w = project_h(T @ H, frame_corners(*s))
            col = [(255, 128, 0), (0, 200, 0), (0, 128, 255), (255, 0, 255), (0, 255, 255)][k % 5]
            if np.all(w > 0):
                cv2.polylines(canvas, [np.round(c * sc).astype(np.int32)], True, col, 2)
                cv2.putText(canvas, str(k), tuple(np.round(c.mean(0) * sc).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 1, col, 2)
        cv2.imwrite(os.path.join(d, f"outlines_ref{ref}.png"), canvas)
        if cinfo["valid"]:
            warped, masks, _, _, _ = warp_all(colors, H_to_ref, cfg)
            pano, _ = blend(warped, masks, cfg)
            save_image(os.path.join(d, f"panorama_ref{ref}.jpg"), pano)
    save_table(d, rows)
    return rows


# ───────────────────────── E9 ─────────────────────────

def e9(taus=(3.0, None)):
    """Parallax: the same pipeline on Set 2. Where and how it breaks.
    Run at tau 3 and at the final tau: at 3 px Set 1 also seemed to have a second layer (see E4 tau sweep)."""
    d = outdir("e9")
    cfg = Config()
    rows = []
    for set_name, folder in (("set1", SET1), ("set2", SET2)):
        paths, colors, grays = load_frames(folder)
        feats = [features(g, cfg) for g in grays]
        for i, tau in [(i, t if t is not None else cfg.tau) for t in taus for i in range(len(grays) - 1)]:
            (ka, da), (kb, db) = feats[i], feats[i + 1]
            m = match(da, db, cfg)
            p, q = ka.xy[m[:, 0]], kb.xy[m[:, 1]]
            H1, in1, info = ransac_homography(p, q, 5000, tau)
            # second dominant plane: RANSAC again on the matches the first H rejected
            rest = ~in1
            H2, in2r, info2 = ransac_homography(p[rest], q[rest], 5000, tau, rng=np.random.default_rng(1))
            in2 = np.zeros(len(p), bool)
            if H2 is not None:
                in2[np.nonzero(rest)[0]] = in2r
            err = transfer_error(H1, p, q)
            hgt = grays[i].shape[0]
            r = {"set": set_name, "tau": tau, "pair": f"{i}-{i + 1}", "matches": len(m), "inliers_H1": int(in1.sum()),
                 "inlier_ratio_H1": float(in1.mean()),
                 "H1_inliers_in_bottom_third": float(np.mean(p[in1, 1] > 2 * hgt / 3)),
                 "matches_in_bottom_third": float(np.mean(p[:, 1] > 2 * hgt / 3)), "inliers_H2_of_rest": int(in2.sum()),
                 "median_residual_all_px": float(np.median(err[np.isfinite(err)])),
                 "H1_H2_disagreement_px": float(np.mean(np.linalg.norm(
                     project(H1, p[in2]) - project(H2, p[in2]), axis=1))) if in2.sum() >= 4 else None}
            rows.append(r)
            if set_name == "set2" and tau == cfg.tau:
                vis = colors[i].copy()
                for k in range(len(p)):
                    col = (0, 200, 0) if in1[k] else ((255, 128, 0) if in2[k] else (0, 0, 255))
                    a = tuple(np.round(p[k]).astype(int)); b = tuple(np.round(q[k]).astype(int))
                    cv2.arrowedLine(vis, a, b, col, 1, tipLength=0.15)
                cv2.putText(vis, "green: H1 inliers  orange: H2 (second plane)  red: neither", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
                cv2.imwrite(os.path.join(d, f"set2_flow_{i}-{i + 1}.jpg"), vis)
                # residual of every match under H1, as a scatter on the first frame
                fig, ax = plt.subplots(figsize=(8, 4.5))
                ax.imshow(cv2.cvtColor(colors[i], cv2.COLOR_BGR2RGB))
                sc = ax.scatter(p[:, 0], p[:, 1], c=np.minimum(err, 50), s=8, cmap="inferno")
                fig.colorbar(sc, ax=ax, label="residual under H1 (px, clipped at 50)")
                ax.set_axis_off(); ax.set_title(f"Set 2 pair {i}-{i + 1}: residuals of a single homography")
                fig.tight_layout(); fig.savefig(os.path.join(d, f"set2_residuals_{i}-{i + 1}.png"), dpi=150); plt.close(fig)
    save_table(d, rows)
    res = run_panorama(SET2, cfg)
    save_image(os.path.join(d, "panorama_set2.jpg"), res["panorama"])
    save_json(d, {"canvas": res["canvas"], "pair_stats": res["pair_stats"]})
    cps = load_checkpoints("set2")
    if cps:
        extra = []
        for key, cp in sorted(cps.items()):
            i = int(key.split("-")[0])
            extra.append({"pair": key, "checkpoint_err_px": reproj_error(res["H_pairs"][i], cp)})
        save_table(d, extra, "checkpoints")
    return rows


# ───────────────────────── final panoramas ─────────────────────────

def panoramas():
    d = outdir("panorama")
    out = {}
    for name, folder in (("set1", SET1), ("set2", SET2)):
        res = run_panorama(folder, Config())
        save_image(os.path.join(d, f"panorama_{name}.jpg"), res["panorama"])
        out[name] = {"canvas": res["canvas"], "ref": res["ref"], "pair_stats": res["pair_stats"],
                     "H_pairs": [H.tolist() for H in res["H_pairs"]]}
        print(name, res["canvas"], [(s["pair"], s["matches"], s["inliers"]) for s in res["pair_stats"]])
    save_json(d, out)
    return out


EXPERIMENTS = {"e1a": e1a, "e1b": e1b, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7,
               "e8": e8, "e9": e9, "panorama": panoramas}
