# Computer Vision Term Project: Panorama from Smartphone Video

A panorama pipeline written in NumPy: Harris / SIFT detection, SIFT description, ratio-test matching,
DLT + RANSAC homography, chaining, inverse/forward warping, and α blending.

Work in progress. Usage and experiment flags will be documented here.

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
