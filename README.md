# Computer Vision Term Project: Panorama from Smartphone Video

A panorama pipeline written in NumPy: Harris / SIFT detection, SIFT description, ratio-test matching,
DLT + RANSAC homography, chaining, inverse/forward warping, and α blending.

## Usage
```bash
python run.py --panorama        # final panoramas of Set 1 and Set 2 -> results/panorama/
python run.py --exp e2          # one experiment -> results/e2/ (table.csv, figures)
python run.py --exp all         # every experiment
python tools/mark_checkpoints.py set1   # mark the check points by hand (E3)
python tools/mark_checkpoints.py e7     # check points between src frames 300 and 180 (E7)
```

| flag | experiment | output |
|---|---|---|
| `--exp e1a` | Harris (fixed scale) vs SIFT detector | `results/e1a/` |
| `--exp e1b` | SIFT descriptor improvements, one at a time, and ablation | `results/e1b/` |
| `--exp e2` | ratio test off / 0.6 / 0.75 / 0.9 | `results/e2/` |
| `--exp e3` | 4-point model vs refit, with/without normalization (check points) | `results/e3/` |
| `--exp e4` | RANSAC iterations x threshold, 10 runs; finer tau sweep on check points that picks the final tau=8 (`tau_sweep.csv`) | `results/e4/` |
| `--exp e5` | forward vs inverse, nearest vs bilinear: holes | `results/e5/` |
| `--exp e6` | blending band widths: seam and ghosting | `results/e6/` |
| `--exp e7` | frame interval 5/15/30/60: inliers, accumulated error | `results/e7/` |
| `--exp e8` | reference frame: area stretch, canvas size | `results/e8/` |
| `--exp e9` | parallax (Set 2 vs Set 1), at tau 3 and the final tau | `results/e9/` |
| `--exp verify` | cross-check against OpenCV (BFMatcher, findHomography, warpPerspective, SIFT, Stitcher) | `results/verify/` |
| `--exp extras` | techniques beyond the lecture switched off (normalization, refit, degenerate check, w<=0 check, half-pixel border, canvas offset) | `results/extras/` |

All random choices use fixed seeds, so every number in the report is reproduced by these commands.

## Code layout (one function per step)
| step | function |
|---|---|
| detection | `panorama/detect.py`: `harris()`, `sift_detect()` |
| description | `panorama/describe.py`: `sift_describe()` with `DescriptorConfig` flags |
| matching | `panorama/match.py`: `match_ratio()` |
| homography | `panorama/homography.py`: `dlt()`, `normalize_points()`, `ransac_homography()` |
| chaining | `panorama/warp.py`: `chain_homographies()`, `compute_canvas()` |
| warping | `panorama/warp.py`: `warp_inverse()`, `warp_forward()` |
| blending | `panorama/blend.py`: `blend_all()` |
| pipeline | `panorama/pipeline.py`: `run_panorama()` and `Config` |
| experiments | `panorama/experiments.py` (E1a-E9), `panorama/checks.py` (verify, extras) |

OpenCV is used only for image I/O, color conversion and drawing, and in the cross-check `--exp verify`. Blurring,
derivatives and resampling are written in NumPy (`panorama/filters.py`).

## Data
- `data/set1_frames/`: Set 1 (rotation sweep), frames chosen at 60 % overlap, with `summary.json` from `extract_frames.py`
- `data/set2_frames/`: Set 2 (walking sideways, parallax)
- `data/set1_everyN/`: Set 1, one frame every N = 5, 15, 30, 60 (E7)

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
`extract_frames.py` and `test_pairs.py` were provided by the course.
