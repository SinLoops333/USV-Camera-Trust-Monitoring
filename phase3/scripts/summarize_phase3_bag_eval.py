#!/usr/bin/env python3
"""Build per-bag summaries + optional CSV from events.jsonl (no ROS).

Dual-threshold reporting (no runtime change):
  - Packaged threshold = runtime policy (from each event's decision_threshold / reliable flag).
  - Characterization threshold = fixed lower τ (default 0.5) for analysis only; recomputed from prob_reliable.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from typing import Any, Dict, List


def _load_events(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize Phase 3 bag eval JSONL.")
    ap.add_argument("events_jsonl", help="Path to events.jsonl")
    ap.add_argument("--write", default="", help="Write combined summary JSON to this path")
    ap.add_argument("--csv", default="", help="Also write flat CSV to this path")
    ap.add_argument(
        "--characterization-threshold",
        type=float,
        default=0.5,
        help="Fixed τ for reporting-only reliable_* counts (default 0.5; does not affect runtime).",
    )
    args = ap.parse_args()

    tau_char = float(args.characterization_threshold)

    events = _load_events(args.events_jsonl)
    by_bag: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in events:
        by_bag[str(e.get("bag_id", "unknown"))].append(e)

    bags_out: Dict[str, Any] = {}
    for bag_id, evs in sorted(by_bag.items()):
        probs = [float(x["prob_reliable"]) for x in evs if "prob_reliable" in x]
        rel = [bool(x["reliable"]) for x in evs if "reliable" in x]
        times = [float(x["wall_time_unix"]) for x in evs if "wall_time_unix" in x]
        dt: List[float] = []
        for i in range(1, len(times)):
            dt.append(times[i] - times[i - 1])

        n = len(evs)
        packaged_thr = evs[-1].get("decision_threshold") if evs else None
        n_packaged = sum(1 for r in rel if r) if rel else 0
        frac_packaged = (n_packaged / len(rel)) if rel else None
        n_char = sum(1 for p in probs if p >= tau_char) if probs else 0
        frac_char = (n_char / len(probs)) if probs else None

        bags_out[bag_id] = {
            "n_scored_events": n,
            "mean_prob_reliable": statistics.mean(probs) if probs else None,
            "median_prob_reliable": statistics.median(probs) if probs else None,
            # Backward compatible: runtime (packaged) policy
            "fraction_reliable": frac_packaged,
            "decision_threshold": packaged_thr,
            "run_id": evs[-1].get("run_id") if evs else None,
            "mean_event_interval_wall_s": statistics.mean(dt) if dt else None,
            "median_event_interval_wall_s": statistics.median(dt) if dt else None,
            # Explicit dual-threshold reporting
            "packaged_threshold": packaged_thr,
            "packaged_n_reliable": n_packaged,
            "packaged_fraction_reliable": frac_packaged,
            "characterization_threshold": tau_char,
            "characterization_n_reliable": n_char,
            "characterization_fraction_reliable": frac_char,
        }

    doc = {
        "schema_version": "phase3_per_bag_summary_v2",
        "source_events_jsonl": args.events_jsonl,
        "total_events": len(events),
        "dual_threshold_reporting": {
            "packaged_threshold_role": "actual runtime decision policy (matches events.reliable)",
            "characterization_threshold": tau_char,
            "characterization_role": "analysis/reporting only; not used by live reliability node",
        },
        "bags": bags_out,
    }

    out_json = args.write or ""
    if out_json:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")

    if args.csv:
        fields = [
            "bag_id",
            "wall_time_unix",
            "aligned_path",
            "prob_reliable",
            "reliable",
            "reliable_characterization",
            "decision_threshold",
            "characterization_threshold",
            "run_id",
        ]
        with open(args.csv, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for e in events:
                pr = float(e.get("prob_reliable", 0.0))
                row = {k: e.get(k, "") for k in fields if k not in ("reliable_characterization", "characterization_threshold")}
                row["characterization_threshold"] = tau_char
                row["reliable_characterization"] = pr >= tau_char
                w.writerow(row)

    # One-screen summary
    print("Phase 3 bag eval summary")
    print("events:", len(events), "bags:", len(bags_out))
    for bid, s in bags_out.items():
        print(
            f"  {bid}: n={s['n_scored_events']} mean_p={s['mean_prob_reliable']!s} "
            f"packaged_frac={s['packaged_fraction_reliable']!s} "
            f"char@{tau_char}={s['characterization_fraction_reliable']!s} "
            f"mean_dt={s['mean_event_interval_wall_s']!s}"
        )

    if not out_json:
        json.dump(doc, sys.stdout, indent=2)
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
