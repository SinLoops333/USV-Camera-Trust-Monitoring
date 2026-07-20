#!/usr/bin/env python3
"""Summarize a short bag-slice events.jsonl for DINO cleanup A/B (midband counts + cleanup stats from aligned JSON)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

LOW_CUT = 0.65


def assign_stratum(p: float, tau_char: float, tau_packaged: float) -> Optional[str]:
    if p < tau_char or p >= tau_packaged:
        return None
    if p < LOW_CUT:
        return "low_midband"
    return "high_midband"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("events_jsonl", type=Path)
    ap.add_argument(
        "--tau-packaged",
        type=float,
        default=0.8823032379150391,
        help="Packaged decision threshold (exclusive upper bound for suppressed midband).",
    )
    ap.add_argument("--tau-char", type=float, default=0.5)
    ap.add_argument("--write", type=Path, default=None)
    args = ap.parse_args()

    path = args.events_jsonl
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    tau_pkg = float(args.tau_packaged)
    tau_c = float(args.tau_char)

    probs = [float(r["prob_reliable"]) for r in rows]
    n_rel = sum(1 for r in rows if r.get("reliable"))
    low_mb = high_mb = 0
    for r in rows:
        if r.get("reliable"):
            continue
        st = assign_stratum(float(r["prob_reliable"]), tau_c, tau_pkg)
        if st == "low_midband":
            low_mb += 1
        elif st == "high_midband":
            high_mb += 1

    n_raw_list: List[int] = []
    n_kept_list: List[int] = []
    n_sup_list: List[int] = []
    for r in rows:
        apath = str(r.get("aligned_path") or "")
        if not apath or not Path(apath).is_file():
            continue
        try:
            doc = json.loads(Path(apath).read_text(encoding="utf-8"))
        except Exception:
            continue
        pm = (doc.get("pair_meta") or {}).get("dino_proposal_cleanup_stats")
        if not isinstance(pm, dict):
            continue
        if "n_raw" in pm:
            n_raw_list.append(int(pm["n_raw"]))
        if "n_kept" in pm:
            n_kept_list.append(int(pm["n_kept"]))
        if "n_suppressed" in pm:
            n_sup_list.append(int(pm["n_suppressed"]))

    doc_out: Dict[str, Any] = {
        "schema_version": "phase3_cleanup_ab_slice_summary_v1",
        "source_events_jsonl": str(path.resolve()),
        "tau_characterization": tau_c,
        "tau_packaged": tau_pkg,
        "low_high_cut": LOW_CUT,
        "n_scored_events": len(rows),
        "prob_reliable_mean": statistics.mean(probs) if probs else None,
        "prob_reliable_median": statistics.median(probs) if probs else None,
        "prob_reliable_min": min(probs) if probs else None,
        "prob_reliable_max": max(probs) if probs else None,
        "n_packaged_reliable": n_rel,
        "n_suppressed_low_midband": low_mb,
        "n_suppressed_high_midband": high_mb,
        "midband_convention": (
            "Unreliable events only; low_midband: [tau_char, 0.65), "
            "high_midband: [0.65, tau_packaged); exclusive of tau_packaged."
        ),
        "dino_cleanup_from_aligned_pair_meta": {
            "n_events_with_stats": len(n_raw_list),
            "mean_n_raw": statistics.mean(n_raw_list) if n_raw_list else None,
            "mean_n_kept": statistics.mean(n_kept_list) if n_kept_list else None,
            "mean_n_suppressed": statistics.mean(n_sup_list) if n_sup_list else None,
            "total_suppressed": sum(n_sup_list) if n_sup_list else None,
        },
    }

    if args.write:
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(json.dumps(doc_out, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(doc_out, indent=2))


if __name__ == "__main__":
    main()
