#!/usr/bin/env python3
"""
Export structured proposal + context branch records (schemas v1) for each frame.

Does not replace benchmark overlays; writes new JSON (+ masks) under data/branch_outputs/.
"""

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

from paired.adapters.context_factory import load_context_adapter
from paired.adapters.proposal_factory import load_proposal_adapter


def _frame_id(rec: dict) -> str:
    return f"{rec['bag']}__{int(rec['seq_in_bag_extract']):06d}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(_ROOT, "configs", "paired_stack.yaml"))
    ap.add_argument("--max-frames", type=int, default=None, help="override yaml max_frames")
    ap.add_argument(
        "--context-only",
        action="store_true",
        help="Only run/export context branch JSON+masks; require existing proposal JSON per frame (proposal branch unchanged).",
    )
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = cfg["project_root"]
    mf = cfg["frame_manifest"]
    mf_path = mf if os.path.isabs(mf) else os.path.join(root, mf)
    bench = cfg["benchmark_config"]
    bench_path = bench if os.path.isabs(bench) else os.path.join(root, bench)

    with open(bench_path, "r", encoding="utf-8") as f:
        bench_cfg = yaml.safe_load(f)
    device = str(bench_cfg.get("device", "cuda"))

    max_frames = args.max_frames if args.max_frames is not None else int(cfg.get("max_frames", 0))

    prop_cfg = cfg["proposal_branch"]
    proposal = None if args.context_only else load_proposal_adapter(prop_cfg, root, device)

    context = load_context_adapter(cfg["context_branch"], bench_path)

    bo = cfg["branch_output_dir"]
    bo_root = bo if os.path.isabs(bo) else os.path.join(root, bo)
    prop_dir = os.path.join(bo_root, cfg["proposal_subdir"])
    ctx_dir = os.path.join(bo_root, cfg["context_subdir"])
    mask_dir = os.path.join(bo_root, cfg["mask_subdir"])
    os.makedirs(prop_dir, exist_ok=True)
    os.makedirs(ctx_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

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
            ts = float(rec["ros_time_sec"])
            bag = str(rec["bag"])

            prop_json = os.path.join(prop_dir, f"{fid}.json")
            if args.context_only and not os.path.isfile(prop_json):
                continue

            if proposal is not None:
                pout = proposal.predict_frame(
                    bgr,
                    frame_id=fid,
                    bag_id=bag,
                    timestamp_sec=ts,
                    source_frame_path=fp,
                )
                with open(prop_json, "w", encoding="utf-8") as out:
                    json.dump(pout.to_dict(), out, indent=2)

            cout = context.predict_frame(
                bgr,
                frame_id=fid,
                bag_id=bag,
                timestamp_sec=ts,
                source_frame_path=fp,
                mask_dir=mask_dir,
            )

            with open(os.path.join(ctx_dir, f"{fid}.json"), "w", encoding="utf-8") as out:
                json.dump(cout.to_dict(), out, indent=2)

            n += 1
            if max_frames > 0 and n >= max_frames:
                break

    mode = "context-only" if args.context_only else "proposal+context"
    print(f"Exported {n} frames ({mode}) under {bo_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
