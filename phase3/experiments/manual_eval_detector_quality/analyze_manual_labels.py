#!/usr/bin/env python3
"""Summarize manual_scores.jsonl: counts, YOLO vs GD wins, per-bag / per-category."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from typing import Any, Dict, List

import yaml

_EXP = os.path.dirname(os.path.abspath(__file__))


def _load_latest_per_frame(jsonl_path: str) -> Dict[str, Dict[str, Any]]:
    latest: Dict[str, Dict[str, Any]] = {}
    if not os.path.isfile(jsonl_path):
        return latest
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            latest[row["frame_id"]] = row
    return latest


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(_EXP, "config.yaml"))
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    out_dir = cfg["output_dir"]
    out_abs = out_dir if os.path.isabs(out_dir) else os.path.join(_EXP, out_dir)
    jsonl_path = os.path.join(out_abs, cfg["labels_jsonl_name"])

    rows = list(_load_latest_per_frame(jsonl_path).values())
    if not rows:
        print(f"No labels found in {jsonl_path}")
        return 1

    by_score = Counter(r["user_score"] for r in rows)
    by_name = Counter(r["score_name"] for r in rows)
    by_bag: Dict[str, Counter] = defaultdict(Counter)
    by_cat: Dict[str, Counter] = defaultdict(Counter)

    for r in rows:
        by_bag[r["bag_id"]][r["user_score"]] += 1
        by_cat[r["category"]][r["user_score"]] += 1

    yolo_wins = by_name.get("yolo_better", 0)
    gd_wins = by_name.get("grounding_dino_better", 0)
    both_u = by_name.get("both_useful", 0)
    neither = by_name.get("neither_useful", 0)
    skip = by_name.get("unclear_skip", 0)

    report = {
        "n_labeled_frames": len(rows),
        "counts_by_score_number": dict(sorted(by_score.items())),
        "counts_by_score_name": dict(by_name),
        "headline": {
            "yolo_better": yolo_wins,
            "grounding_dino_better": gd_wins,
            "both_useful": both_u,
            "neither_useful": neither,
            "unclear_skip": skip,
        },
        "per_bag": {bag: dict(c) for bag, c in sorted(by_bag.items())},
        "per_category": {cat: dict(c) for cat, c in sorted(by_cat.items())},
    }

    out_report = os.path.join(out_abs, "labels", "summary.json")
    os.makedirs(os.path.dirname(out_report), exist_ok=True)
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report["headline"], indent=2))
    print(f"Wrote {out_report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
