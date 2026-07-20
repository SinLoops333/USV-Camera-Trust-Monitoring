#!/usr/bin/env python3
"""Post-process a six-bag characterize run: split events.jsonl per bag, per-bag summaries,
cleanup/midband slice stats, aggregate JSON, and simple bar plots.

Expects layout:
  RUN_DIR/raw/events.jsonl
  RUN_DIR/raw/per_bag_summary.json (optional; regenerated from split)
  RUN_DIR/<bag_id>/ ... created here
  RUN_DIR/summary/characterize_sixbag_summary.json
  RUN_DIR/summary/plots/*.png
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent

TAU_PACKAGED_DEFAULT = 0.8823032379150391
TAU_CHAR_DEFAULT = 0.5

BAG_ORDER = [
    "dusk_barge",
    "dusk_mooring",
    "dusk_party_glare",
    "move_pass_launch",
    "night_bridge",
    "night_tanker",
]


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_events(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def note_for_bag(
    n: int,
    mean_p: Optional[float],
    pkg_frac: Optional[float],
    high_mb: int,
    low_mb: int,
) -> str:
    flags: List[str] = []
    if n < 20:
        flags.append("low_event_count")
    if pkg_frac is not None and n >= 10 and pkg_frac <= 0.05:
        flags.append("very_few_packaged_reliable")
    if pkg_frac is not None and pkg_frac >= 0.5:
        flags.append("high_packaged_fraction")
    if mean_p is not None and mean_p >= 0.92:
        flags.append("score_ceiling_like_mean")
    if n > 0 and (high_mb + low_mb) / n > 0.35:
        flags.append("midband_heavy")
    if not flags:
        return "healthy"
    return "; ".join(flags)


def run_cmd(cmd: List[str]) -> None:
    r = subprocess.run(cmd, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"command failed ({r.returncode}): {' '.join(cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="e.g. test/run_characterize_sixbag_active_20260419",
    )
    ap.add_argument(
        "--tau-packaged",
        type=float,
        default=TAU_PACKAGED_DEFAULT,
    )
    ap.add_argument("--tau-char", type=float, default=TAU_CHAR_DEFAULT)
    args = ap.parse_args()

    run_dir: Path = args.run_dir.resolve()
    raw = run_dir / "raw"
    events_path = raw / "events.jsonl"
    if not events_path.is_file():
        print(f"missing {events_path}", file=sys.stderr)
        sys.exit(1)

    tau_pkg = float(args.tau_packaged)
    tau_c = float(args.tau_char)

    all_rows = load_events(events_path)
    by_bag: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in all_rows:
        bid = str(e.get("bag_id", "unknown"))
        by_bag[bid].append(e)

    summarize_py = SCRIPT_DIR / "summarize_phase3_bag_eval.py"
    cleanup_py = SCRIPT_DIR / "summarize_cleanup_ab_slice.py"

    per_bag_out: Dict[str, Any] = {}

    for bid in BAG_ORDER:
        bag_dir = run_dir / bid
        raw_dir = bag_dir / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        evs = by_bag.get(bid, [])
        bag_events = raw_dir / "events.jsonl"
        with open(bag_events, "w", encoding="utf-8") as f:
            for row in evs:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        run_cmd(
            [
                sys.executable,
                str(summarize_py),
                str(bag_events),
                "--write",
                str(raw_dir / "per_bag_summary.json"),
                "--csv",
                str(raw_dir / "events.csv"),
                "--characterization-threshold",
                str(tau_c),
            ]
        )

        cleanup_path = raw_dir / "cleanup_slice_summary.json"
        run_cmd(
            [
                sys.executable,
                str(cleanup_py),
                str(bag_events),
                "--tau-packaged",
                str(tau_pkg),
                "--tau-char",
                str(tau_c),
                "--write",
                str(cleanup_path),
            ]
        )
        cleanup_doc = load_json(cleanup_path)

        # Copy shared logs into each bag folder for a self-contained artifact
        for name in ("launch.log", "roscore.log"):
            src = raw / name
            if src.is_file():
                shutil.copy2(src, raw_dir / name)
        rb = raw / f"rosbag_{bid}.log"
        if rb.is_file():
            shutil.copy2(rb, raw_dir / rb.name)

        summ = load_json(raw_dir / "per_bag_summary.json")
        bag_meta = (summ.get("bags") or {}).get(bid) or {}
        low_mb = int(cleanup_doc.get("n_suppressed_low_midband") or 0)
        high_mb = int(cleanup_doc.get("n_suppressed_high_midband") or 0)
        dino = cleanup_doc.get("dino_cleanup_from_aligned_pair_meta") or {}

        n = int(bag_meta.get("n_scored_events") or 0)
        mean_p = bag_meta.get("mean_prob_reliable")
        med_p = bag_meta.get("median_prob_reliable")
        pkg_n = int(bag_meta.get("packaged_n_reliable") or 0)
        pkg_f = bag_meta.get("packaged_fraction_reliable")
        char_n = int(bag_meta.get("characterization_n_reliable") or 0)
        char_f = bag_meta.get("characterization_fraction_reliable")

        per_bag_out[bid] = {
            "n_scored_events": n,
            "mean_prob_reliable": mean_p,
            "median_prob_reliable": med_p,
            "packaged_n_reliable": pkg_n,
            "packaged_fraction_reliable": pkg_f,
            "characterization_threshold": tau_c,
            "characterization_n_reliable": char_n,
            "characterization_fraction_reliable": char_f,
            "low_midband_count": low_mb,
            "high_midband_count": high_mb,
            "midband_convention": cleanup_doc.get("midband_convention"),
            "cleanup": {
                "mean_n_raw": dino.get("mean_n_raw"),
                "mean_n_kept": dino.get("mean_n_kept"),
                "mean_n_suppressed": dino.get("mean_n_suppressed"),
                "total_suppressed": dino.get("total_suppressed"),
                "n_events_with_cleanup_stats": dino.get("n_events_with_stats"),
            },
            "notes": note_for_bag(n, float(mean_p) if mean_p is not None else None, float(pkg_f) if pkg_f is not None else None, high_mb, low_mb),
        }

    # Aggregate
    total_n = sum(per_bag_out[b]["n_scored_events"] for b in BAG_ORDER)
    total_pkg = sum(per_bag_out[b]["packaged_n_reliable"] for b in BAG_ORDER)
    total_char = sum(per_bag_out[b]["characterization_n_reliable"] for b in BAG_ORDER)
    total_low_mb = sum(per_bag_out[b]["low_midband_count"] for b in BAG_ORDER)
    total_high_mb = sum(per_bag_out[b]["high_midband_count"] for b in BAG_ORDER)

    mean_suppressed_list = [
        per_bag_out[b]["cleanup"]["mean_n_suppressed"]
        for b in BAG_ORDER
        if per_bag_out[b]["cleanup"]["mean_n_suppressed"] is not None
    ]

    doc = {
        "schema_version": "phase3_characterize_sixbag_summary_v1",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_directory": str(run_dir),
        "active_stack": {
            "proposal_branch": "grounding_dino",
            "context_branch": "mask2former",
            "labels": "proxy_v2.0",
            "feature_set": "14D_handcrafted_interaction",
            "checkpoint_relative": "outputs/phase5_reliability/run_interactfeat_v20_20260416/checkpoint_best_pr_auc.pt",
            "packaged_threshold": tau_pkg,
            "paired_stack": "configs/paired_stack.yaml",
            "proposal_cleanup": "ON",
        },
        "protocol": {
            "eval_protocol": "characterize",
            "effective_max_rate_hz": 1.0,
            "replay_rate": 0.5,
            "bag_timeline_duration_sec": 60,
            "warmup_wall_sec": 360,
        },
        "bags_ordered": list(BAG_ORDER),
        "per_bag": per_bag_out,
        "aggregate": {
            "n_scored_events_total": total_n,
            "packaged_n_reliable_total": total_pkg,
            "packaged_fraction_reliable_weighted": (total_pkg / total_n) if total_n else None,
            "characterization_n_reliable_total": total_char,
            "characterization_fraction_reliable_weighted": (total_char / total_n) if total_n else None,
            "low_midband_count_total": total_low_mb,
            "high_midband_count_total": total_high_mb,
            "mean_of_per_bag_mean_n_suppressed": statistics.mean(mean_suppressed_list)
            if mean_suppressed_list
            else None,
        },
        "notes_and_caveats": [
            "Warmup 360s; launch may still log 'models ready not seen' — producer loads on first image (see docs/EVAL_PROTOCOL.md).",
            "Do not diff event counts directly against light-protocol (0.2 Hz) bundles; regime-level trends only.",
            "Midband strata: unreliable events only; low [0.5,0.65), high [0.65, tau_packaged).",
        ],
    }

    summary_dir = run_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    out_json = summary_dir / "characterize_sixbag_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")

    # Plots
    plots_dir = summary_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    labels_short = [b.replace("_", "\n") for b in BAG_ORDER]
    x = range(len(BAG_ORDER))

    pkg_fracs = [per_bag_out[b]["packaged_fraction_reliable"] or 0.0 for b in BAG_ORDER]
    char_fracs = [per_bag_out[b]["characterization_fraction_reliable"] or 0.0 for b in BAG_ORDER]
    low_counts = [per_bag_out[b]["low_midband_count"] for b in BAG_ORDER]
    high_counts = [per_bag_out[b]["high_midband_count"] for b in BAG_ORDER]
    mean_sup = [
        float(per_bag_out[b]["cleanup"]["mean_n_suppressed"] or 0.0)
        for b in BAG_ORDER
    ]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x, pkg_fracs, color="steelblue")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels_short, fontsize=8)
    ax.set_ylabel("packaged_fraction_reliable")
    ax.set_ylim(0, 1.05)
    ax.set_title("Packaged fraction reliable (tau ≈ 0.8823)")
    fig.tight_layout()
    fig.savefig(plots_dir / "packaged_fraction_reliable_by_bag.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x, char_fracs, color="seagreen")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels_short, fontsize=8)
    ax.set_ylabel("characterization_fraction_reliable")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Characterization fraction reliable (tau = {tau_c})")
    fig.tight_layout()
    fig.savefig(plots_dir / "characterization_fraction_reliable_by_bag.png", dpi=120)
    plt.close(fig)

    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar([i - w / 2 for i in x], low_counts, width=w, label="low_midband", color="coral")
    ax.bar([i + w / 2 for i in x], high_counts, width=w, label="high_midband", color="darkorange")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels_short, fontsize=8)
    ax.set_ylabel("count")
    ax.legend()
    ax.set_title("Midband counts (unreliable events only)")
    fig.tight_layout()
    fig.savefig(plots_dir / "midband_counts_by_bag.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x, mean_sup, color="slategray")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels_short, fontsize=8)
    ax.set_ylabel("mean n_suppressed / event")
    ax.set_title("Proposal cleanup: mean boxes suppressed per scored event")
    fig.tight_layout()
    fig.savefig(plots_dir / "cleanup_mean_n_suppressed_by_bag.png", dpi=120)
    plt.close(fig)

    print(f"wrote {out_json}")
    print(f"plots -> {plots_dir}")


if __name__ == "__main__":
    main()
