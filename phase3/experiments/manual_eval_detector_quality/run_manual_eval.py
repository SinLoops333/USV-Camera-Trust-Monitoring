#!/usr/bin/env python3
"""Side-by-side OpenCV viewer: score YOLO11 vs Grounding DINO usefulness, JSONL + CSV, resume-safe."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import yaml

_EXP = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_EXP))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np

from paired.schemas.proposal import ProposalBranchOutput

WINDOW = "manual_eval_detector_quality"

SCORE_NAMES = {
    1: "yolo_better",
    2: "grounding_dino_better",
    3: "both_useful",
    4: "neither_useful",
    5: "unclear_skip",
}


def _load_proposal(path: str) -> ProposalBranchOutput:
    with open(path, "r", encoding="utf-8") as f:
        return ProposalBranchOutput.from_dict(json.load(f))


def _draw_panel(
    bgr: np.ndarray,
    prop: ProposalBranchOutput,
    *,
    title: str,
    box_color: Tuple[int, int, int],
) -> np.ndarray:
    vis = bgr.copy()
    h, w = vis.shape[:2]
    for p in prop.proposals:
        x1, y1, x2, y2 = [int(round(x)) for x in p.bbox.xyxy]
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
    cv2.rectangle(vis, (0, 0), (w, 36), (40, 40, 40), -1)
    cv2.putText(vis, title, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2)
    foot = f"n={len(prop.proposals)}"
    cv2.putText(vis, foot, (8, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, box_color, 2)
    return vis


def _scale_max_height(img: np.ndarray, max_h: int) -> np.ndarray:
    h, w = img.shape[:2]
    if h <= max_h:
        return img
    scale = max_h / float(h)
    return cv2.resize(img, (int(round(w * scale)), max_h), interpolation=cv2.INTER_AREA)


def _concat_side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lh, lw = left.shape[:2]
    rh, rw = right.shape[:2]
    target_h = max(lh, rh)
    if lh != target_h:
        left = cv2.resize(left, (int(round(lw * target_h / lh)), target_h), interpolation=cv2.INTER_AREA)
    if rh != target_h:
        right = cv2.resize(right, (int(round(rw * target_h / rh)), target_h), interpolation=cv2.INTER_AREA)
    return np.hstack([left, right])


def _load_jsonl_scores(path: str) -> Dict[str, Dict[str, Any]]:
    """frame_id -> last row dict (by file order)."""
    last: Dict[str, Dict[str, Any]] = {}
    if not os.path.isfile(path):
        return last
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            last[row["frame_id"]] = row
    return last


def _append_jsonl(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _ensure_csv_header(path: str, fieldnames: List[str]) -> None:
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()


def _append_csv(path: str, row: Dict[str, Any], fieldnames: List[str]) -> None:
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writerow(row)


def _print_help() -> None:
    print(
        """
Keys:
  1  YOLO11 better / more useful
  2  Grounding DINO better / more useful
  3  both useful
  4  neither useful
  5  unclear / skip
  b  back one sample
  h  print this help
  q  quit (progress saved)
"""
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(_EXP, "config.yaml"))
    ap.add_argument(
        "--subset",
        default=None,
        help="override path to subset_manifest.json (default: output/subset_manifest.json)",
    )
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    project_root = cfg["project_root"]
    out_dir = cfg["output_dir"]
    out_abs = out_dir if os.path.isabs(out_dir) else os.path.join(_EXP, out_dir)
    subset_path = args.subset or os.path.join(out_abs, cfg["subset_manifest_name"])
    labels_jsonl = os.path.join(out_abs, cfg["labels_jsonl_name"])
    labels_csv = os.path.join(out_abs, cfg["labels_csv_name"])
    max_h = int(cfg.get("display", {}).get("max_panel_height", 960))

    if not os.path.isfile(subset_path):
        print(f"Missing subset manifest: {subset_path}", file=sys.stderr)
        print("Run: python3 stratify_subset.py", file=sys.stderr)
        return 1

    with open(subset_path, "r", encoding="utf-8") as f:
        manifest_doc = json.load(f)
    samples: List[Dict[str, Any]] = manifest_doc["samples"]

    scored = _load_jsonl_scores(labels_jsonl)
    fieldnames = [
        "frame_id",
        "bag_id",
        "category",
        "user_score",
        "score_name",
        "timestamp_utc",
        "frame_path_rel",
        "yolo_proposal_json_rel",
        "grounding_dino_proposal_json_rel",
        "water_mask_path_rel",
        "meta_json",
    ]
    _ensure_csv_header(labels_csv, fieldnames)

    idx = 0
    n = len(samples)
    while idx < n and samples[idx]["frame_id"] in scored:
        idx += 1

    if idx >= n:
        print("All samples already have a score in", labels_jsonl)
        print("To re-label, delete or archive that file, or add new rows manually (latest wins in analyze script).")
        return 0

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    _print_help()
    print(f"Starting at {idx + 1}/{n} — {samples[idx]['frame_id']} ({samples[idx]['category']})")

    help_until = 0

    while 0 <= idx < n:
        s = samples[idx]
        fid = s["frame_id"]
        fp = s["frame_path_rel"]
        abs_img = fp if os.path.isabs(fp) else os.path.join(project_root, fp)
        ypath = s["yolo_proposal_json_rel"]
        spath = s["grounding_dino_proposal_json_rel"]
        abs_y = ypath if os.path.isabs(ypath) else os.path.join(project_root, ypath)
        abs_s = spath if os.path.isabs(spath) else os.path.join(project_root, spath)

        bgr = cv2.imread(abs_img)
        if bgr is None:
            print(f"Skip missing image: {abs_img}")
            idx += 1
            continue

        yolo = _load_proposal(abs_y)
        sup = _load_proposal(abs_s)

        left = _draw_panel(bgr, yolo, title="YOLO11", box_color=(0, 165, 255))
        right = _draw_panel(bgr, sup, title="Grounding DINO (supp.)", box_color=(255, 64, 255))
        combo = _concat_side_by_side(left, right)
        combo = _scale_max_height(combo, max_h)

        bar_h = 72
        canvas = np.zeros((combo.shape[0] + bar_h, combo.shape[1], 3), dtype=np.uint8)
        canvas[:] = (30, 30, 30)
        canvas[bar_h : bar_h + combo.shape[0], 0 : combo.shape[1]] = combo

        meta = f"{idx + 1}/{n}  |  {fid}  |  bag={s['bag_id']}  |  cat={s['category']}"
        cv2.putText(canvas, meta, (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
        hint = "1-5 score | b back | h help | q quit"
        cv2.putText(canvas, hint, (8, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 100), 1)

        if time.time() < help_until:
            y0 = bar_h + 44
            for i, line in enumerate(
                [
                    "1 YOLO better  2 GD better  3 both  4 neither  5 skip",
                    "Usefulness = maritime-relevant, localized, useful for fusion",
                ]
            ):
                cv2.putText(canvas, line, (8, y0 + i * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (100, 220, 255), 1)

        cv2.imshow(WINDOW, canvas)
        key = cv2.waitKey(0) & 0xFF

        if key == ord("q"):
            print("Quit — progress saved to", labels_jsonl)
            break
        if key == ord("b"):
            idx = max(0, idx - 1)
            print(f"Back -> {idx + 1}/{n}")
            continue
        if key == ord("h"):
            help_until = time.time() + 8.0
            _print_help()
            continue

        score_val: Optional[int] = None
        if ord("1") <= key <= ord("5"):
            score_val = key - ord("0")

        if score_val is None:
            continue

        ts = datetime.now(timezone.utc).isoformat()
        record = {
            "frame_id": fid,
            "bag_id": s["bag_id"],
            "category": s["category"],
            "frame_path_rel": fp,
            "yolo_proposal_json_rel": ypath,
            "grounding_dino_proposal_json_rel": spath,
            "water_mask_path_rel": s.get("water_mask_path_rel", ""),
            "user_score": score_val,
            "score_name": SCORE_NAMES[score_val],
            "timestamp_utc": ts,
            "meta": s.get("meta", {}),
        }
        _append_jsonl(labels_jsonl, record)
        csv_row = {
            **{k: record[k] for k in record if k != "meta"},
            "meta_json": json.dumps(record["meta"], ensure_ascii=False),
        }
        _append_csv(labels_csv, csv_row, fieldnames)
        scored[fid] = record
        print(f"  saved {fid} -> {score_val} ({SCORE_NAMES[score_val]})")

        idx += 1
        while idx < n and samples[idx]["frame_id"] in scored:
            idx += 1

        if idx < n:
            print(f"Next: {idx + 1}/{n} — {samples[idx]['frame_id']}")

    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
