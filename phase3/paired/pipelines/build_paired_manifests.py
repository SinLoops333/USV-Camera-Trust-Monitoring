#!/usr/bin/env python3
"""
Build frame-level and proposal-level paired manifests + optional proposal-aligned context records.

Requires: run export_branch_outputs.py first (or same session).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import yaml

from paired.alignment.proposal_context import compute_proposal_aligned_context
from paired.schemas.context import ContextBranchOutput
from paired.schemas.fusion import ProposalContextPair
from paired.schemas.proposal import ProposalBranchOutput


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(_ROOT, "configs", "paired_stack.yaml"))
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = cfg["project_root"]
    mf = cfg["frame_manifest"]
    mf_path = mf if os.path.isabs(mf) else os.path.join(root, mf)

    bo = cfg["branch_output_dir"]
    bo_root = bo if os.path.isabs(bo) else os.path.join(root, bo)
    prop_dir = os.path.join(bo_root, cfg["proposal_subdir"])
    ctx_dir = os.path.join(bo_root, cfg["context_subdir"])

    paired = cfg["paired_dir"]
    paired_root = paired if os.path.isabs(paired) else os.path.join(root, paired)
    os.makedirs(paired_root, exist_ok=True)
    frame_out = cfg["frame_paired_manifest"]
    frame_out_path = frame_out if os.path.isabs(frame_out) else os.path.join(root, frame_out)
    prop_out = cfg["proposal_paired_manifest"]
    prop_out_path = prop_out if os.path.isabs(prop_out) else os.path.join(root, prop_out)

    aligned_root = cfg.get("aligned_subdir", "data/paired/aligned")
    aligned_root = aligned_root if os.path.isabs(aligned_root) else os.path.join(root, aligned_root)
    rec_dir = cfg.get("aligned_records_subdir", "data/paired/aligned/records")
    rec_dir = rec_dir if os.path.isabs(rec_dir) else os.path.join(root, rec_dir)
    patch_root = cfg.get("context_patch_subdir", "data/paired/aligned/context_patches")
    patch_root = patch_root if os.path.isabs(patch_root) else os.path.join(root, patch_root)
    os.makedirs(rec_dir, exist_ok=True)
    if cfg.get("alignment", {}).get("save_context_patches", True):
        os.makedirs(patch_root, exist_ok=True)

    expand = float(cfg.get("alignment", {}).get("expand_ratio", 1.35))
    save_patches = bool(cfg.get("alignment", {}).get("save_context_patches", True))

    # Import cv2 / numpy for mask load
    import cv2
    import numpy as np

    n_frames = 0
    n_props = 0

    with open(mf_path, "r", encoding="utf-8") as mf_in, open(frame_out_path, "w", encoding="utf-8") as mf_out, open(
        prop_out_path, "w", encoding="utf-8"
    ) as pf_out:

        for line in mf_in:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            fid = f"{rec['bag']}__{int(rec['seq_in_bag_extract']):06d}"
            pj = os.path.join(prop_dir, f"{fid}.json")
            cj = os.path.join(ctx_dir, f"{fid}.json")
            if not os.path.isfile(pj) or not os.path.isfile(cj):
                continue

            with open(pj, encoding="utf-8") as f:
                pdat = ProposalBranchOutput.from_dict(json.load(f))
            with open(cj, encoding="utf-8") as f:
                cdat = ContextBranchOutput.from_dict(json.load(f))

            frame_row = {
                "frame_id": fid,
                "bag_id": rec["bag"],
                "seq_in_bag_extract": rec["seq_in_bag_extract"],
                "ros_time_sec": rec["ros_time_sec"],
                "frame_path": rec["frame_path"],
                "proposal_branch_impl": pdat.branch_impl,
                "context_branch_impl": cdat.branch_impl,
                "proposal_record_path": os.path.relpath(pj, root),
                "context_record_path": os.path.relpath(cj, root),
                "context_mask_path": cdat.mask.path if cdat.mask else None,
                "num_proposals": len(pdat.proposals),
                "context_water_area_frac": cdat.summary.water_area_frac,
            }
            mf_out.write(json.dumps(frame_row) + "\n")
            n_frames += 1

            water = None
            if cdat.mask and os.path.isfile(cdat.mask.path):
                water = cv2.imread(cdat.mask.path, cv2.IMREAD_GRAYSCALE)
            if water is None:
                water = np.zeros((pdat.image_height, pdat.image_width), dtype=np.uint8)

            patch_dir = patch_root if save_patches else None

            for pr in pdat.proposals:
                aligned = compute_proposal_aligned_context(
                    water,
                    pr.bbox,
                    expand_ratio=expand,
                    patch_dir=patch_dir,
                    frame_id=fid,
                    proposal_index=pr.proposal_index,
                )
                pair = ProposalContextPair(
                    frame_id=fid,
                    proposal_index=pr.proposal_index,
                    bbox=pr.bbox,
                    context=cdat,
                    aligned=aligned,
                    pair_meta={"proposal_record_path": os.path.relpath(pj, root)},
                )
                rec_path = os.path.join(rec_dir, f"{fid}_p{pr.proposal_index:03d}.json")
                with open(rec_path, "w", encoding="utf-8") as rf:
                    json.dump(pair.to_dict(), rf, indent=2)

                prow = {
                    "frame_id": fid,
                    "bag_id": rec["bag"],
                    "proposal_index": pr.proposal_index,
                    "ros_time_sec": rec["ros_time_sec"],
                    "frame_path": rec["frame_path"],
                    "xyxy": list(pr.bbox.xyxy),
                    "class_id": pr.bbox.class_id,
                    "class_name": pr.bbox.class_name,
                    "score": pr.bbox.score,
                    "proposal_record_path": os.path.relpath(pj, root),
                    "context_record_path": os.path.relpath(cj, root),
                    "aligned_record_path": os.path.relpath(rec_path, root),
                    "water_frac_inside_box": aligned.water_frac_inside_box,
                    "water_frac_in_expanded_roi": aligned.water_frac_in_expanded_roi,
                    "iou_water_mask_box": aligned.iou_water_mask_box,
                }
                pf_out.write(json.dumps(prow) + "\n")
                n_props += 1

    print(f"Wrote {n_frames} frame rows -> {frame_out_path}")
    print(f"Wrote {n_props} proposal rows -> {prop_out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
