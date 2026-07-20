#!/usr/bin/env python3
"""Quick qualitative stats on saved overlays (brightness / variance sanity check)."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", required=True)
    ap.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap.add_argument("--sample", type=int, default=8)
    args = ap.parse_args()
    odir = os.path.join(args.root, "outputs", args.track, "overlays")
    files = sorted(glob.glob(os.path.join(odir, "*.png")))[: args.sample]
    if not files:
        print("no overlays in", odir)
        return 1
    means = []
    stds = []
    for p in files:
        im = cv2.imread(p)
        if im is None:
            continue
        means.append(float(im.mean()))
        stds.append(float(im.std()))
    print(f"track={args.track} sampled={len(files)} mean_of_means={np.mean(means):.2f} mean_std={np.mean(stds):.2f}")
    mpath = os.path.join(args.root, "outputs", args.track, "metrics.json")
    if os.path.isfile(mpath):
        with open(mpath, encoding="utf-8") as f:
            m = json.load(f)
        print("metrics keys:", sorted(m.keys())[:12], "...")
        if "temporal_summary" in m:
            print("temporal_summary:", json.dumps(m["temporal_summary"], indent=2)[:800])
    return 0


if __name__ == "__main__":
    sys.exit(main())
