#!/usr/bin/env python3
"""Run the panorama pipeline and the experiments of the term project.

    python run.py --panorama          # final panoramas of Set 1 and Set 2 -> results/panorama/
    python run.py --exp e2            # one experiment -> results/e2/
    python run.py --exp verify        # cross-check against OpenCV -> results/verify/
    python run.py --exp extras        # techniques beyond the lecture, switched off -> results/extras/
    python run.py --exp all           # every experiment
Experiments: e1a e1b e2 e3 e4 e5 e6 e7 e8 e9 verify extras
(E3, E4, E7 and parts of verify/extras use the hand-marked check points in data/)
"""
import argparse
import time

from panorama.experiments import EXPERIMENTS
from panorama.checks import CHECKS

EXPERIMENTS = {**EXPERIMENTS, **CHECKS}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", choices=[k for k in EXPERIMENTS if k != "panorama"] + ["all"])
    ap.add_argument("--panorama", action="store_true", help="build the final panoramas")
    a = ap.parse_args()
    todo = []
    if a.panorama:
        todo.append("panorama")
    if a.exp == "all":
        todo += [k for k in EXPERIMENTS if k != "panorama"]
    elif a.exp:
        todo.append(a.exp)
    if not todo:
        ap.print_help()
        return
    for name in todo:
        print(f"\n===== {name} =====")
        t = time.time()
        EXPERIMENTS[name]()
        print(f"({name} took {time.time() - t:.1f} s)")


if __name__ == "__main__":
    main()
