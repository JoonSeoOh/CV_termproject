#!/usr/bin/env python3
"""Mark check points by hand, for E3 (reprojection error) and E7 (accumulated error).

Usage
  python tools/mark_checkpoints.py set1     # adjacent pairs of data/set1_frames -> data/checkpoints_set1.json
  python tools/mark_checkpoints.py e7       # src frame 300 vs 180 (in every E7 folder) -> data/checkpoints_e7.json
  python tools/mark_checkpoints.py set2     # adjacent pairs of data/set2_frames (optional, for E9)

How to mark one point
  1. In the big window, click roughly on a feature in the LEFT image (first frame of the pair).
  2. A zoom window opens (8x). Click the exact spot there.
  3. Do the same for the same physical point in the RIGHT image.
  Repeat for 5 points spread over the overlapping region (corners of windows, sign letters, ...).

Keys (in the big window)
  u : undo the last click        n : save this pair and go to the next one
  r : restart this pair          q : save and quit
Points are saved after every completed pair; running again resumes and skips finished pairs.
Coordinates are in pixels of the extracted frames (pixel centres at integers), as the handout asks.
"""
import json
import os
import sys
import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ZOOM, ZR = 8, 30                     # zoom factor and half-size (source pixels) of the zoom window
VIEW_W = 1800                        # width of the overview window (both frames side by side)


def jobs(mode):
    if mode in ("set1", "set2"):
        folder = os.path.join(ROOT, "data", f"{mode}_frames")
        files = sorted(f for f in os.listdir(folder) if f.startswith("frame_"))
        pairs = [(f"{i}-{i + 1}", os.path.join(folder, files[i]), os.path.join(folder, files[i + 1]))
                 for i in range(len(files) - 1)]
        return pairs, os.path.join(ROOT, "data", f"checkpoints_{mode}.json")
    if mode == "e7":
        # src frames 300 (last frame common to every interval) and 180 (reference); identical files in
        # every set1_everyN folder, taken from every60: frame_005 = src 300, frame_003 = src 180
        folder = os.path.join(ROOT, "data", "set1_every60")
        return ([("300-180", os.path.join(folder, "frame_005.jpg"), os.path.join(folder, "frame_003.jpg"))],
                os.path.join(ROOT, "data", "checkpoints_e7.json"))
    sys.exit(__doc__)


class Marker:
    def __init__(self, key, pa, pb):
        self.key = key
        self.A, self.B = cv2.imread(pa), cv2.imread(pb)
        self.h, self.w = self.A.shape[:2]
        self.s = VIEW_W / (2 * self.w)
        self.pts = []                 # flat list of (side, x, y) in source pixels
        self.pending = None           # (side, rough x, rough y) waiting for the zoom click

    def side_xy(self, vx, vy):
        x, y = vx / self.s, vy / self.s
        return (0, x, y) if x < self.w else (1, x - self.w, y)

    def draw(self):
        canvas = np.hstack([self.A, self.B]).copy()
        for k, (side, x, y) in enumerate(self.pts):
            px = int(round(x + side * self.w)), int(round(y))
            col = (0, 0, 255) if side == 0 else (0, 200, 0)
            cv2.circle(canvas, px, 6, col, 2)
            cv2.putText(canvas, str(k // 2 + 1), (px[0] + 8, px[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
        view = cv2.resize(canvas, (VIEW_W, int(self.h * self.s)), interpolation=cv2.INTER_AREA)
        nxt = "LEFT" if len(self.pts) % 2 == 0 else "RIGHT"
        msg = f"pair {self.key}  points {len(self.pts) // 2}  next: {nxt}   [u]ndo [r]estart [n]ext [q]uit"
        cv2.putText(view, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("checkpoints", view)

    def on_view(self, ev, vx, vy, *_):
        if ev != cv2.EVENT_LBUTTONDOWN:
            return
        side, x, y = self.side_xy(vx, vy)
        want = len(self.pts) % 2
        if side != want:
            print(f"  click in the {'LEFT' if want == 0 else 'RIGHT'} image")
            return
        self.pending = (side, x, y)
        self.show_zoom()

    def show_zoom(self):
        side, x, y = self.pending
        img = self.A if side == 0 else self.B
        cx, cy = int(round(x)), int(round(y))
        pad = cv2.copyMakeBorder(img, ZR, ZR, ZR, ZR, cv2.BORDER_CONSTANT, value=0)
        crop = pad[cy:cy + 2 * ZR + 1, cx:cx + 2 * ZR + 1]
        z = cv2.resize(crop, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
        self.zoom_origin = (cx - ZR, cy - ZR)
        cv2.imshow("zoom (click the exact spot)", z)
        cv2.setMouseCallback("zoom (click the exact spot)", self.on_zoom)

    def on_zoom(self, ev, zx, zy, *_):
        if ev != cv2.EVENT_LBUTTONDOWN or self.pending is None:
            return
        # the centre of zoomed pixel k covers [k*ZOOM, (k+1)*ZOOM): map back with half-pixel care
        x = self.zoom_origin[0] + (zx + 0.5) / ZOOM - 0.5
        y = self.zoom_origin[1] + (zy + 0.5) / ZOOM - 0.5
        self.pts.append((self.pending[0], round(x, 2), round(y, 2)))
        self.pending = None
        cv2.destroyWindow("zoom (click the exact spot)")
        self.draw()

    def result(self):
        p = self.pts[: len(self.pts) // 2 * 2]
        return [[p[i][1], p[i][2], p[i + 1][1], p[i + 1][2]] for i in range(0, len(p), 2)]


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    pairs, out = jobs(mode)
    data = json.load(open(out)) if os.path.exists(out) else {}
    cv2.namedWindow("checkpoints", cv2.WINDOW_AUTOSIZE)
    for key, pa, pb in pairs:
        if len(data.get(key, [])) >= 5:
            print(f"{key}: already has {len(data[key])} points, skipped")
            continue
        m = Marker(key, pa, pb)
        cv2.setMouseCallback("checkpoints", m.on_view)
        m.draw()
        print(f"pair {key}: {os.path.basename(pa)} (left) -> {os.path.basename(pb)} (right)")
        while True:
            k = cv2.waitKey(30) & 0xFF
            if k == ord("u") and m.pts:
                m.pts.pop(); m.draw()
            elif k == ord("r"):
                m.pts = []; m.draw()
            elif k in (ord("n"), ord("q")):
                res = m.result()
                if res:
                    data[key] = res
                    json.dump(data, open(out, "w"), indent=1)
                    print(f"  saved {len(res)} points for {key} -> {out}")
                if len(res) < 5:
                    print("  note: the handout asks for 5 points per pair")
                if k == ord("q"):
                    cv2.destroyAllWindows()
                    return
                break
    cv2.destroyAllWindows()
    print("done:", out)


if __name__ == "__main__":
    main()
