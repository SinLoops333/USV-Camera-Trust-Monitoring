#!/usr/bin/env python3
"""
Batch-score reliability for each row of proposal_paired_manifest.jsonl using the packaged
operating point (PR-AUC checkpoint + calibrated threshold) by default.

This is the minimal Phase 3 batch inference path: it does NOT fall back to checkpoint_best.pt
or threshold 0.5 unless you pass explicit overrides.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from training.reliability_operating_point import (
    PackagedReliabilityRuntime,
    default_active_operating_point_path,
    probs_to_reliable,
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Score p(reliable) per manifest row using packaged operating point defaults."
    )
    ap.add_argument(
        "--manifest",
        required=True,
        help="proposal_paired_manifest.jsonl (paths relative to project root)",
    )
    ap.add_argument(
        "--operating-point",
        default=None,
        help=f"Override operating point JSON (default: {default_active_operating_point_path()})",
    )
    ap.add_argument("--project-root", default=_ROOT, help="camera_phase3_restart root")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--also-legacy-0p5",
        action="store_true",
        help="Extra CSV columns for t=0.5 (reference only; not the active policy)",
    )
    args = ap.parse_args()

    root = os.path.abspath(args.project_root)
    manifest_path = args.manifest if os.path.isabs(args.manifest) else os.path.join(root, args.manifest)
    if not os.path.isfile(manifest_path):
        print(f"Missing manifest: {manifest_path}", file=sys.stderr)
        return 1

    rt = PackagedReliabilityRuntime(
        operating_point_path=args.operating_point,
        device=args.device,
        project_root=root,
    )

    fields = [
        "frame_id",
        "proposal_index",
        "bag_id",
        "prob_reliable",
        "reliable_active_policy",
        "decision_threshold",
        "threshold_criterion",
        "checkpoint_selection",
    ]
    if args.also_legacy_0p5:
        fields.extend(["reliable_at_0p5"])

    w = csv.DictWriter(sys.stdout, fieldnames=fields)
    w.writeheader()

    n = 0
    with open(manifest_path, "r", encoding="utf-8") as mf:
        for line in mf:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            aligned_rel = row["aligned_record_path"]
            aligned_path = aligned_rel if os.path.isabs(aligned_rel) else os.path.join(root, aligned_rel)
            prob, rel = rt.predict_aligned_json_file(aligned_path)
            rec = {
                "frame_id": row["frame_id"],
                "proposal_index": row["proposal_index"],
                "bag_id": row["bag_id"],
                "prob_reliable": f"{prob:.8f}",
                "reliable_active_policy": int(rel),
                "decision_threshold": f"{rt.threshold:.10f}",
                "threshold_criterion": rt.threshold_criterion,
                "checkpoint_selection": str(rt._checkpoint_payload.get("selection", "")),
            }
            if args.also_legacy_0p5:
                rec["reliable_at_0p5"] = int(probs_to_reliable(np.array([prob]), 0.5)[0])
            w.writerow(rec)
            n += 1
            if args.limit is not None and n >= args.limit:
                break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
