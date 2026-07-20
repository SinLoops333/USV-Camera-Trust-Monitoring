#!/usr/bin/env python3
"""Build a reproducible stratified subset manifest from existing YOLO + Grounding DINO JSON."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import yaml

_EXP = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_EXP))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
from paired.alignment.proposal_context import _iou_box_water
from paired.schemas.proposal import ProposalBranchOutput


def _load_proposal(path: str) -> ProposalBranchOutput:
    with open(path, "r", encoding="utf-8") as f:
        return ProposalBranchOutput.from_dict(json.load(f))


def _frame_metrics(prop: ProposalBranchOutput, water_u8: Optional[np.ndarray]) -> Dict[str, Any]:
    w, h = prop.image_width, prop.image_height
    ious: List[float] = []
    for p in prop.proposals:
        if water_u8 is not None:
            x1, y1, x2, y2 = p.bbox.xyxy
            rect = (
                int(max(0, min(w - 1, round(x1)))),
                int(max(0, min(h - 1, round(y1)))),
                int(max(0, min(w, round(x2)))),
                int(max(0, min(h, round(y2)))),
            )
            if rect[2] <= rect[0]:
                rect = (rect[0], rect[1], min(w, rect[0] + 1), rect[3])
            if rect[3] <= rect[1]:
                rect = (rect[0], rect[1], rect[2], min(h, rect[1] + 1))
            ious.append(_iou_box_water(water_u8, rect))
    return {"n": len(prop.proposals), "max_iou": max(ious) if ious else 0.0}


def _sup_has_maritime_label(sup: ProposalBranchOutput) -> bool:
    maritime_kw = ("boat", "ship", "vessel", "barge", "buoy", "channel", "dock", "pier", "wharf", "mast", "sail")
    for p in sup.proposals:
        ln = (p.bbox.class_name or "").lower()
        if any(k in ln for k in maritime_kw):
            return True
    return False


def _assign_category(my: Dict[str, Any], ms: Dict[str, Any], sup_maritime: bool) -> str:
    yn, sn = my["n"], ms["n"]
    if yn == 0 and sn == 0:
        return "both_empty"
    if yn == 0 and sn > 0:
        return "yolo_empty_sup_nonempty"
    if yn > 0 and sn == 0:
        return "yolo_only_empty_sup"
    if ms["max_iou"] < 0.01 and my["max_iou"] < 0.01:
        return "high_sup_low_water_iou"
    if sup_maritime:
        return "maritime_labels"
    return "both_nonempty"


def _interleave(buckets: Dict[str, List[Dict[str, Any]]], category_order: List[str]) -> List[Dict[str, Any]]:
    """Round-robin merge to avoid long runs of one category."""
    queues = {c: list(buckets.get(c, [])) for c in category_order}
    out: List[Dict[str, Any]] = []
    round_idx = 0
    while any(queues[c] for c in category_order):
        progressed = False
        for c in category_order:
            q = queues[c]
            if round_idx < len(q):
                out.append(q[round_idx])
                progressed = True
        if not progressed:
            break
        round_idx += 1
    return out


def build_subset(
    *,
    project_root: str,
    frame_paired_manifest: str,
    yolo_dir: str,
    sup_dir: str,
    seed: int,
    per_category: int,
) -> Dict[str, Any]:
    import random

    rng = random.Random(seed)
    mf_path = frame_paired_manifest if os.path.isabs(frame_paired_manifest) else os.path.join(project_root, frame_paired_manifest)

    raw_by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    with open(mf_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            fid = rec["frame_id"]
            bag = rec["bag_id"]
            mask_path = rec["context_mask_path"]
            mpath = mask_path if os.path.isabs(mask_path) else os.path.join(project_root, mask_path)
            water = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)

            ypath = os.path.join(yolo_dir, f"{fid}.json")
            spath = os.path.join(sup_dir, f"{fid}.json")
            if not os.path.isfile(ypath) or not os.path.isfile(spath):
                continue

            yolo = _load_proposal(ypath)
            sup = _load_proposal(spath)
            my = _frame_metrics(yolo, water)
            ms = _frame_metrics(sup, water)
            sup_maritime = _sup_has_maritime_label(sup)
            cat = _assign_category(my, ms, sup_maritime)
            fp = rec["frame_path"]
            try:
                wrel = os.path.relpath(mpath, project_root)
                if wrel.startswith(".."):
                    wrel = mask_path
            except ValueError:
                wrel = mask_path

            entry = {
                "frame_id": fid,
                "bag_id": bag,
                "category": cat,
                "frame_path_rel": fp,
                "yolo_proposal_json_rel": os.path.relpath(ypath, project_root),
                "grounding_dino_proposal_json_rel": os.path.relpath(spath, project_root),
                "water_mask_path_rel": wrel,
                "meta": {
                    "yolo_n": my["n"],
                    "sup_n": ms["n"],
                    "yolo_max_iou": round(my["max_iou"], 6),
                    "sup_max_iou": round(ms["max_iou"], 6),
                },
            }
            raw_by_cat[cat].append(entry)

    category_order = [
        "both_empty",
        "yolo_empty_sup_nonempty",
        "high_sup_low_water_iou",
        "maritime_labels",
        "both_nonempty",
        "yolo_only_empty_sup",
    ]

    picked_by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for c in category_order:
        pool = list(raw_by_cat.get(c, []))
        rng.shuffle(pool)
        take = pool[: min(per_category, len(pool))]
        picked_by_cat[c] = take

    samples = _interleave(picked_by_cat, category_order)
    for i, s in enumerate(samples):
        s["order"] = i

    return {
        "schema_version": "1.0",
        "seed": seed,
        "per_category_target": per_category,
        "source": "detector_coverage_diagnostic_outputs",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "category_counts_in_subset": {c: len(picked_by_cat.get(c, [])) for c in category_order},
        "category_counts_available": {c: len(raw_by_cat.get(c, [])) for c in category_order},
        "samples": samples,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build stratified subset_manifest.json")
    ap.add_argument("--config", default=os.path.join(_EXP, "config.yaml"))
    ap.add_argument("--force", action="store_true", help="overwrite existing subset manifest")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    project_root = cfg["project_root"]
    diag_cfg_path = cfg["diagnostic_config"]
    if not os.path.isabs(diag_cfg_path):
        diag_cfg_path = os.path.normpath(os.path.join(_EXP, diag_cfg_path))
    with open(diag_cfg_path, "r", encoding="utf-8") as f:
        diag = yaml.safe_load(f)

    yolo_sub = diag["yolo11_proposals_subdir"]
    yolo_dir = yolo_sub if os.path.isabs(yolo_sub) else os.path.join(project_root, yolo_sub)
    sup_rel = diag["outputs"]["proposals_subdir"]
    sup_dir = sup_rel if os.path.isabs(sup_rel) else os.path.join(project_root, sup_rel)

    st = cfg["stratify"]
    mf = cfg["frame_paired_manifest"]
    mf_abs = mf if os.path.isabs(mf) else os.path.join(project_root, mf)

    out_dir = cfg["output_dir"]
    out_dir_abs = out_dir if os.path.isabs(out_dir) else os.path.join(_EXP, out_dir)
    os.makedirs(out_dir_abs, exist_ok=True)
    manifest_path = os.path.join(out_dir_abs, cfg["subset_manifest_name"])

    if os.path.isfile(manifest_path) and not args.force:
        print(f"Subset manifest already exists: {manifest_path}")
        print("Use --force to rebuild (will not affect saved labels).")
        return 0

    doc = build_subset(
        project_root=project_root,
        frame_paired_manifest=mf_abs,
        yolo_dir=yolo_dir,
        sup_dir=sup_dir,
        seed=int(st["seed"]),
        per_category=int(st["per_category"]),
    )

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)

    print(f"Wrote {len(doc['samples'])} samples to {manifest_path}")
    print("Counts in subset:", doc["category_counts_in_subset"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
