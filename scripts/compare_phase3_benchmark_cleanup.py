#!/usr/bin/env python3
"""Compare two Phase 3 benchmark run dirs (e.g. pre- vs post–proposal-cleanup)."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LOW_CUT = 0.65


def load_events(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def assign_stratum(p: float, tau_char: float, tau_pkg: float) -> Optional[str]:
    if p < tau_char or p >= tau_pkg:
        return None
    if p < LOW_CUT:
        return "low_midband"
    return "high_midband"


def bag_metrics(
    evs: List[Dict[str, Any]], tau_char: float, tau_pkg: float
) -> Dict[str, Any]:
    probs = [float(x["prob_reliable"]) for x in evs if "prob_reliable" in x]
    rel = [bool(x["reliable"]) for x in evs if "reliable" in x]
    n = len(evs)
    n_pack = sum(1 for r in rel if r)
    low_mb = high_mb = 0
    for e in evs:
        if e.get("reliable"):
            continue
        st = assign_stratum(float(e["prob_reliable"]), tau_char, tau_pkg)
        if st == "low_midband":
            low_mb += 1
        elif st == "high_midband":
            high_mb += 1

    n_raw: List[int] = []
    n_kept: List[int] = []
    n_sup: List[int] = []
    for e in evs:
        ap = str(e.get("aligned_path") or "")
        if not ap:
            continue
        pth = Path(ap)
        if not pth.is_file():
            continue
        try:
            doc = json.loads(pth.read_text(encoding="utf-8"))
        except Exception:
            continue
        pm = (doc.get("pair_meta") or {}).get("dino_proposal_cleanup_stats")
        if not isinstance(pm, dict):
            continue
        if "n_raw" in pm:
            n_raw.append(int(pm["n_raw"]))
        if "n_kept" in pm:
            n_kept.append(int(pm["n_kept"]))
        if "n_suppressed" in pm:
            n_sup.append(int(pm["n_suppressed"]))

    return {
        "n_scored_events": n,
        "mean_prob_reliable": statistics.mean(probs) if probs else None,
        "median_prob_reliable": statistics.median(probs) if probs else None,
        "packaged_n_reliable": n_pack,
        "n_suppressed_low_midband": low_mb,
        "n_suppressed_high_midband": high_mb,
        "cleanup_mean_n_raw": statistics.mean(n_raw) if n_raw else None,
        "cleanup_mean_n_kept": statistics.mean(n_kept) if n_kept else None,
        "cleanup_mean_n_suppressed": statistics.mean(n_sup) if n_sup else None,
        "cleanup_n_events_with_stats": len(n_raw),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline_run_dir", type=Path, help="Pre-cleanup benchmark (e.g. test/run_benchmark_full_20260416)")
    ap.add_argument("new_run_dir", type=Path, help="Post-cleanup benchmark; comparison JSON written here")
    ap.add_argument(
        "--tau-packaged",
        type=float,
        default=0.8823032379150391,
    )
    ap.add_argument("--tau-char", type=float, default=0.5)
    args = ap.parse_args()

    base = args.baseline_run_dir.resolve()
    new = args.new_run_dir.resolve()
    tau_pkg = float(args.tau_packaged)
    tau_c = float(args.tau_char)

    be = base / "raw" / "events.jsonl"
    ne = new / "raw" / "events.jsonl"
    if not be.is_file() or not ne.is_file():
        print("need raw/events.jsonl in both run dirs", file=sys.stderr)
        sys.exit(1)

    base_evs = load_events(be)
    new_evs = load_events(ne)
    by_base: Dict[str, List[Dict[str, Any]]] = {}
    by_new: Dict[str, List[Dict[str, Any]]] = {}
    for e in base_evs:
        by_base.setdefault(str(e.get("bag_id", "unknown")), []).append(e)
    for e in new_evs:
        by_new.setdefault(str(e.get("bag_id", "unknown")), []).append(e)

    bag_ids = sorted(set(by_base.keys()) | set(by_new.keys()))
    per_bag: Dict[str, Any] = {}
    for bid in bag_ids:
        mb = bag_metrics(by_base.get(bid, []), tau_c, tau_pkg)
        mn = bag_metrics(by_new.get(bid, []), tau_c, tau_pkg)
        per_bag[bid] = {"baseline": mb, "cleanup_enabled": mn, "delta": {
            "n_scored_events": (mn["n_scored_events"] - mb["n_scored_events"]),
            "mean_prob_reliable": (
                (mn["mean_prob_reliable"] or 0) - (mb["mean_prob_reliable"] or 0)
                if mb["mean_prob_reliable"] is not None and mn["mean_prob_reliable"] is not None
                else None
            ),
            "packaged_n_reliable": (mn["packaged_n_reliable"] - mb["packaged_n_reliable"]),
            "n_suppressed_high_midband": (
                (mn["n_suppressed_high_midband"] - mb["n_suppressed_high_midband"])
            ),
            "n_suppressed_low_midband": (
                (mn["n_suppressed_low_midband"] - mb["n_suppressed_low_midband"])
            ),
        }}

    out_dir = new / "comparison_vs_benchmark_full_20260416"
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema_version": "phase3_benchmark_cleanup_comparison_v1",
        "baseline_run_directory": str(base),
        "new_run_directory": str(new),
        "tau_characterization": tau_c,
        "tau_packaged_exclusive_upper": tau_pkg,
        "low_high_midband_cut": LOW_CUT,
        "midband_note": "Counts are unreliable-only: tau_char <= p < tau_packaged.",
        "per_bag": per_bag,
    }
    (out_dir / "comparison_summary.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")

    # Simple comparison plots (new vs baseline bars)
    plot_dir = out_dir / "comparison_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(bag_ids))
    w = 0.35
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    nb = [per_bag[b]["baseline"]["n_scored_events"] for b in bag_ids]
    nn = [per_bag[b]["cleanup_enabled"]["n_scored_events"] for b in bag_ids]
    axes[0, 0].bar(x - w / 2, nb, width=w, label="baseline (pre-cleanup run)", color="steelblue")
    axes[0, 0].bar(x + w / 2, nn, width=w, label="cleanup on", color="darkorange")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(bag_ids, rotation=35, ha="right")
    axes[0, 0].set_ylabel("n_scored_events")
    axes[0, 0].set_title("Scored events (wall-clock gated)")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, axis="y", alpha=0.3)

    mb = [per_bag[b]["baseline"]["mean_prob_reliable"] or 0.0 for b in bag_ids]
    mn = [per_bag[b]["cleanup_enabled"]["mean_prob_reliable"] or 0.0 for b in bag_ids]
    axes[0, 1].bar(x - w / 2, mb, width=w, label="baseline", color="steelblue")
    axes[0, 1].bar(x + w / 2, mn, width=w, label="cleanup on", color="darkorange")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(bag_ids, rotation=35, ha="right")
    axes[0, 1].set_ylabel("mean prob_reliable")
    axes[0, 1].set_title("Mean probability")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, axis="y", alpha=0.3)

    hb = [per_bag[b]["baseline"]["n_suppressed_high_midband"] for b in bag_ids]
    hn = [per_bag[b]["cleanup_enabled"]["n_suppressed_high_midband"] for b in bag_ids]
    axes[1, 0].bar(x - w / 2, hb, width=w, label="baseline", color="seagreen")
    axes[1, 0].bar(x + w / 2, hn, width=w, label="cleanup on", color="coral")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(bag_ids, rotation=35, ha="right")
    axes[1, 0].set_ylabel("count")
    axes[1, 0].set_title("High-midband count (unreliable)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, axis="y", alpha=0.3)

    cb = [per_bag[b]["cleanup_enabled"]["cleanup_mean_n_suppressed"] or 0.0 for b in bag_ids]
    axes[1, 1].bar(x, cb, width=0.6, color="purple", alpha=0.75)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(bag_ids, rotation=35, ha="right")
    axes[1, 1].set_ylabel("mean boxes suppressed / event")
    axes[1, 1].set_title("Cleanup (new run only; baseline N/A)")
    axes[1, 1].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Phase 3 benchmark: baseline vs proposal cleanup")
    fig.tight_layout()
    fig.savefig(plot_dir / "cleanup_benchmark_comparison.png", dpi=120)
    plt.close(fig)

    print(f"[compare] wrote {out_dir / 'comparison_summary.json'} and plots -> {plot_dir}")


if __name__ == "__main__":
    main()
