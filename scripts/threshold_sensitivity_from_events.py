#!/usr/bin/env python3
"""
Offline threshold sweep from Phase 3 bag-eval events.jsonl (no model / graph changes).

Usage:
  python3 scripts/threshold_sensitivity_from_events.py \\
    --events-jsonl test/run_benchmark_full_20260416/raw/events.jsonl \\
    --out-dir test/run_benchmark_full_20260416/threshold_sensitivity
"""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from typing import Any

import numpy as np


def load_events(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def sweep_for_probs(probs: np.ndarray, taus: np.ndarray) -> list[dict[str, Any]]:
    n = int(probs.size)
    out: list[dict[str, Any]] = []
    for tau in taus:
        mask = probs >= float(tau)
        n_rel = int(mask.sum())
        frac = float(n_rel / n) if n else 0.0
        mean_above = float(probs[mask].mean()) if n_rel else None
        row: dict[str, Any] = {
            "tau": float(tau),
            "n_scored_events": n,
            "n_reliable": n_rel,
            "fraction_reliable": frac,
        }
        if mean_above is not None:
            row["mean_prob_given_reliable"] = mean_above
        out.append(row)
    return out


def try_plot(
    per_bag: dict[str, list[dict[str, Any]]],
    aggregate: list[dict[str, Any]],
    taus: np.ndarray,
    packaged_tau: float | None,
    out_dir: str,
) -> None:
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    bag_ids = sorted(per_bag.keys())

    for bag_id in bag_ids:
        rows = per_bag[bag_id]
        ta = [r["tau"] for r in rows]
        fr = [r["fraction_reliable"] for r in rows]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(ta, fr, marker="o", ms=3, lw=1.5)
        if packaged_tau is not None:
            ax.axvline(packaged_tau, color="C3", ls="--", lw=1.2, label=f"packaged τ={packaged_tau:.4f}")
        ax.set_xlabel("threshold τ")
        ax.set_ylabel("fraction_reliable")
        ax.set_title(f"Threshold sensitivity — {bag_id}")
        ax.set_xlim(taus.min(), taus.max())
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"per_bag_threshold_curve_{bag_id}.png"), dpi=150)
        plt.close(fig)

    ta = [r["tau"] for r in aggregate]
    fr = [r["fraction_reliable"] for r in aggregate]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ta, fr, marker="o", ms=3, lw=1.5, color="k")
    if packaged_tau is not None:
        ax.axvline(packaged_tau, color="C3", ls="--", lw=1.2, label=f"packaged τ={packaged_tau:.4f}")
    ax.set_xlabel("threshold τ")
    ax.set_ylabel("fraction_reliable (all bags pooled)")
    ax.set_title("Aggregate threshold sensitivity — six-bag benchmark")
    ax.set_xlim(taus.min(), taus.max())
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "aggregate_threshold_curve.png"), dpi=150)
    plt.close(fig)

    # Heatmap: bags x tau -> fraction_reliable (rows match sweep order)
    mat = np.zeros((len(bag_ids), len(taus)))
    for i, bid in enumerate(bag_ids):
        rows_b = per_bag[bid]
        for j in range(len(taus)):
            mat[i, j] = rows_b[j]["fraction_reliable"]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    ax.set_yticks(range(len(bag_ids)))
    ax.set_yticklabels(bag_ids, fontsize=8)
    ax.set_xticks(range(0, len(taus), max(1, len(taus) // 12)))
    ax.set_xticklabels([f"{taus[i]:.2f}" for i in range(0, len(taus), max(1, len(taus) // 12))], rotation=45, ha="right")
    ax.set_xlabel("τ (column index →)")
    ax.set_title("fraction_reliable heatmap (rows=bags)")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="fraction_reliable")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "threshold_heatmap_bags_vs_tau.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--events-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tau-min", type=float, default=0.50)
    ap.add_argument("--tau-max", type=float, default=0.95)
    ap.add_argument("--tau-step", type=float, default=0.02)
    ap.add_argument("--packaged-threshold", type=float, default=None)
    args = ap.parse_args()

    # Include tau_max even when step does not land exactly (e.g. 0.95 with step 0.02).
    taus = np.arange(args.tau_min, args.tau_max + 1e-9, args.tau_step)
    taus = np.round(taus, 6)
    if taus.size == 0 or float(taus[-1]) < float(args.tau_max) - 1e-6:
        taus = np.unique(np.append(taus, np.round(args.tau_max, 6)))

    events = load_events(args.events_jsonl)
    by_bag: dict[str, list[float]] = defaultdict(list)
    all_probs: list[float] = []
    for e in events:
        by_bag[str(e["bag_id"])].append(float(e["prob_reliable"]))
        all_probs.append(float(e["prob_reliable"]))

    per_bag: dict[str, list[dict[str, Any]]] = {}
    for bag_id, probs_list in sorted(by_bag.items()):
        probs = np.asarray(probs_list, dtype=np.float64)
        per_bag[bag_id] = sweep_for_probs(probs, taus)

    agg_probs = np.asarray(all_probs, dtype=np.float64)
    aggregate = sweep_for_probs(agg_probs, taus)

    os.makedirs(args.out_dir, exist_ok=True)
    sweep_meta = {
        "schema_version": "phase3_threshold_sensitivity_v1",
        "source_events_jsonl": os.path.abspath(args.events_jsonl),
        "n_events_total": len(events),
        "tau_grid": {
            "min": float(taus.min()),
            "max": float(taus.max()),
            "step": float(args.tau_step),
            "values": [float(x) for x in taus],
        },
        "packaged_threshold_used_in_original_run": float(events[0]["decision_threshold"]) if events else None,
        "cli_packaged_threshold_override": args.packaged_threshold,
    }

    per_bag_payload = {"meta": sweep_meta, "per_bag": per_bag}
    with open(os.path.join(args.out_dir, "threshold_sweep_per_bag.json"), "w", encoding="utf-8") as f:
        json.dump(per_bag_payload, f, indent=2)

    agg_payload = {
        "meta": sweep_meta,
        "aggregate_all_bags_pooled": aggregate,
    }
    with open(os.path.join(args.out_dir, "threshold_sweep_aggregate.json"), "w", encoding="utf-8") as f:
        json.dump(agg_payload, f, indent=2)

    pt = args.packaged_threshold
    if pt is None and events:
        pt = float(events[0]["decision_threshold"])

    try:
        try_plot(per_bag, aggregate, taus, pt, args.out_dir)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
