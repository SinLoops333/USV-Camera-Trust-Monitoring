#!/usr/bin/env python3
"""Run supplemental Grounding DINO on the same frames as `data/frames/manifest.jsonl`."""

from __future__ import annotations

import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import yaml

_EXP_DIR = os.path.dirname(os.path.abspath(__file__))
if _EXP_DIR not in sys.path:
    sys.path.insert(0, _EXP_DIR)
from grounding_dino_offline import GroundingDinoSupplementalDetector


def _frame_id(rec: dict) -> str:
    return f"{rec['bag']}__{int(rec['seq_in_bag_extract']):06d}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "config.yaml"),
    )
    ap.add_argument("--max-frames", type=int, default=None)
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    root = cfg["project_root"]
    mf = cfg["frame_manifest"]
    mf_path = mf if os.path.isabs(mf) else os.path.join(root, mf)

    sup = cfg["supplemental"]
    out_cfg = cfg["outputs"]
    prop_rel = out_cfg["proposals_subdir"]
    prop_dir = prop_rel if os.path.isabs(prop_rel) else os.path.join(root, prop_rel)
    os.makedirs(prop_dir, exist_ok=True)

    det = GroundingDinoSupplementalDetector(
        model_id=str(sup["model_id"]),
        text_prompt=str(sup["text_prompt"]),
        device=str(sup.get("device", "cuda")),
        box_threshold=float(sup.get("box_threshold", 0.25)),
        text_threshold=float(sup.get("text_threshold", 0.25)),
        max_proposals_per_frame=int(sup.get("max_proposals_per_frame", 50)),
    )

    max_frames = args.max_frames if args.max_frames is not None else 0
    n = 0
    with open(mf_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            fid = _frame_id(rec)
            fp = rec["frame_path"]
            abs_fp = fp if os.path.isabs(fp) else os.path.join(root, fp)
            bgr = cv2.imread(abs_fp)
            if bgr is None:
                continue

            pout = det.predict_frame_bgr(
                bgr,
                frame_id=fid,
                bag_id=str(rec["bag"]),
                timestamp_sec=float(rec["ros_time_sec"]),
                source_frame_path=fp,
            )
            with open(os.path.join(prop_dir, f"{fid}.json"), "w", encoding="utf-8") as out:
                json.dump(pout.to_dict(), out, indent=2)

            n += 1
            if max_frames > 0 and n >= max_frames:
                break
            if n % 40 == 0:
                print(f"  {n} frames...", flush=True)

    print(f"Wrote {n} supplemental proposal JSON files under {prop_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
