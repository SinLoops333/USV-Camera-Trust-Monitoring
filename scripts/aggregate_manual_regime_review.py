#!/usr/bin/env python3
"""Aggregate stratified manual regime review labels into JSON, CSVs, plots, and findings."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TAU = 0.8823032379150391


def regime_prefix(rid: str) -> str:
    if rid.startswith("DPG_POS"):
        return "DPG_POS"
    if rid.startswith("NB_HI"):
        return "NB_HI"
    if rid.startswith("MPL_LOW"):
        return "MPL_LOW"
    if rid.startswith("DB_ROPE"):
        return "DB_ROPE"
    if rid.startswith("NT_ROPE"):
        return "NT_ROPE"
    if rid.startswith("NT_BLD"):
        return "NT_BLD"
    if rid.startswith("DM_TAIL"):
        return "DM_TAIL"
    return "other"


def packaged_runtime_unreliable(row: Dict[str, str]) -> bool:
    """Matches runtime: not (reliable or prob>=tau)."""
    try:
        p = float(row.get("prob_reliable", 0))
    except (TypeError, ValueError):
        p = 0.0
    rel = str(row.get("reliable", "")).lower() in ("true", "1", "yes")
    # CSV may not have reliable column in sheet - merge from candidates
    return not (rel or p >= TAU)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--packet-dir",
        type=Path,
        default=None,
        help="manual_regime_review_packet dir (default: .../test/run_characterize_sixbag_active_20260419/manual_regime_review_packet)",
    )
    args = ap.parse_args()
    root = args.packet_dir
    if root is None:
        root = Path(__file__).resolve().parent.parent / "test/run_characterize_sixbag_active_20260419/manual_regime_review_packet"
    root = root.resolve()
    sheet = root / "sheets" / "regime_review_label_sheet.csv"
    cand_json = root / "selected_events" / "review_candidates.json"
    out = root / "analysis"
    tbl = out / "tables"
    plots = out / "plots"
    for d in (out, tbl, plots):
        d.mkdir(parents=True, exist_ok=True)

    candidates: Dict[str, Dict[str, Any]] = {}
    if cand_json.is_file():
        doc = json.loads(cand_json.read_text(encoding="utf-8"))
        for c in doc.get("candidates") or []:
            candidates[str(c["review_id"])] = c

    rows: List[Dict[str, str]] = []
    with sheet.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(dict(row))

    merged: List[Dict[str, Any]] = []
    for r in rows:
        rid = r.get("review_id", "")
        c = candidates.get(rid, {})
        p = float(r.get("prob_reliable") or c.get("prob_reliable") or 0)
        rel = c.get("reliable")
        if rel is None:
            rel = str(r.get("reliable", "")).lower() in ("true", "1")
        else:
            rel = bool(rel)
        merged.append(
            {
                **r,
                "prob_reliable": p,
                "reliable": rel,
                "stratum": r.get("stratum") or c.get("stratum"),
                "bag_id": r.get("bag_id") or c.get("bag_id"),
                "proposal_class_name": r.get("proposal_class_name") or c.get("proposal_class_name"),
                "packaged_runtime_positive": rel or p >= TAU,
            }
        )

    labels = [m.get("reviewer_label", "").strip() for m in merged]
    label_counts = Counter(labels)

    by_regime: Counter = Counter()
    by_stratum: Counter = Counter()
    by_bag: Counter = Counter()
    by_class: Counter = Counter()
    by_regime_label: Dict[str, Counter] = defaultdict(Counter)
    by_stratum_label: Dict[str, Counter] = defaultdict(Counter)
    by_bag_label: Dict[str, Counter] = defaultdict(Counter)
    by_class_label: Dict[str, Counter] = defaultdict(Counter)

    for m in merged:
        rid = m["review_id"]
        lab = m.get("reviewer_label", "").strip()
        reg = regime_prefix(rid)
        st = m.get("stratum", "unknown")
        bag = m.get("bag_id", "unknown")
        cls = m.get("proposal_class_name", "unknown") or "unknown"
        by_regime[reg] += 1
        by_stratum[st] += 1
        by_bag[bag] += 1
        by_class[cls] += 1
        by_regime_label[reg][lab] += 1
        by_stratum_label[st][lab] += 1
        by_bag_label[bag][lab] += 1
        by_class_label[cls][lab] += 1

    # Score band = stratum (same definitions as diagnosis)
    bands = ["packaged_reliable", "high_midband", "low_midband", "low_score"]
    useful_by_band: Dict[str, Tuple[int, int]] = {}
    for b in bands:
        sub = [m for m in merged if m.get("stratum") == b]
        n = len(sub)
        u = sum(1 for m in sub if m.get("reviewer_label") == "reliable_useful")
        useful_by_band[b] = (u, n)

    # Human useful vs packaged runtime
    mismatch_rows: List[Dict[str, Any]] = []
    for m in merged:
        human_u = m.get("reviewer_label") == "reliable_useful"
        pkg = m.get("packaged_runtime_positive")
        if human_u and not pkg:
            mismatch_rows.append(
                {
                    "review_id": m["review_id"],
                    "bag_id": m.get("bag_id"),
                    "stratum": m.get("stratum"),
                    "prob_reliable": m.get("prob_reliable"),
                    "proposal_class_name": m.get("proposal_class_name"),
                    "reviewer_label": m.get("reviewer_label"),
                }
            )

    summary: Dict[str, Any] = {
        "schema_version": "phase3_manual_regime_review_summary_v1",
        "n_reviewed": len(merged),
        "packaged_threshold": TAU,
        "overall_label_counts": dict(label_counts),
        "by_regime_prefix": {k: dict(by_regime_label[k]) for k in sorted(by_regime_label.keys())},
        "by_stratum": {k: dict(by_stratum_label[k]) for k in sorted(by_stratum_label.keys())},
        "by_bag": {k: dict(by_bag_label[k]) for k in sorted(by_bag_label.keys())},
        "by_class": {k: dict(by_class_label[k]) for k in sorted(by_class_label.keys())},
        "human_reliable_useful_rate_by_score_stratum": {
            b: {"reliable_useful": useful_by_band[b][0], "n": useful_by_band[b][1]}
            for b in bands
        },
        "human_reliable_useful_but_packaged_runtime_unreliable": {
            "count": len(mismatch_rows),
            "rows": mismatch_rows,
        },
    }

    (out / "manual_review_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    def write_counter_csv(path: Path, title: str, keys: List[str], counter_dict: Dict[str, Counter]) -> None:
        all_labels = sorted(set(label_counts.keys()) - {""})
        if not all_labels:
            all_labels = ["reliable_useful", "ambiguous", "not_reliable_or_not_useful", "proxy_label_mismatch_suspected", "skip_defer"]
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow([title, "n_total"] + all_labels)
            for k in keys:
                c = counter_dict.get(k, Counter())
                tot = sum(c.values())
                w.writerow([k, tot] + [c.get(lab, 0) for lab in all_labels])

    write_counter_csv(tbl / "labels_by_regime.csv", "regime_prefix", sorted(by_regime_label.keys()), by_regime_label)
    write_counter_csv(tbl / "labels_by_stratum.csv", "stratum", bands, {k: by_stratum_label[k] for k in bands if k in by_stratum_label})
    write_counter_csv(
        tbl / "labels_by_bag.csv",
        "bag_id",
        sorted(by_bag_label.keys()),
        by_bag_label,
    )
    write_counter_csv(
        tbl / "labels_by_class.csv",
        "proposal_class_name",
        sorted(by_class_label.keys()),
        by_class_label,
    )

    with (tbl / "human_vs_score_band.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["score_stratum", "n", "n_reliable_useful", "rate_reliable_useful", "n_ambiguous", "n_other"])
        for b in bands:
            u, n = useful_by_band[b]
            amb = by_stratum_label[b].get("ambiguous", 0) if b in by_stratum_label else 0
            other = n - u - amb
            rate = (u / n) if n else 0.0
            w.writerow([b, n, u, f"{rate:.4f}", amb, other])

    with (tbl / "candidate_level_with_labels.csv").open("w", encoding="utf-8", newline="") as f:
        fields = [
            "review_id",
            "bag_id",
            "stratum",
            "proposal_class_name",
            "prob_reliable",
            "packaged_runtime_positive",
            "reviewer_label",
            "reviewer_confidence",
            "reviewer_notes",
            "human_vs_packaged_mismatch",
        ]
        wo = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wo.writeheader()
        for m in merged:
            hu = m.get("reviewer_label") == "reliable_useful"
            pkg = m.get("packaged_runtime_positive")
            wo.writerow(
                {
                    "review_id": m.get("review_id"),
                    "bag_id": m.get("bag_id"),
                    "stratum": m.get("stratum"),
                    "proposal_class_name": m.get("proposal_class_name"),
                    "prob_reliable": m.get("prob_reliable"),
                    "packaged_runtime_positive": pkg,
                    "reviewer_label": m.get("reviewer_label"),
                    "reviewer_confidence": m.get("reviewer_confidence"),
                    "reviewer_notes": m.get("reviewer_notes"),
                    "human_vs_packaged_mismatch": hu and not pkg,
                }
            )

    # Plots
    regimes = sorted(by_regime_label.keys())
    useful = [by_regime_label[r].get("reliable_useful", 0) for r in regimes]
    amb = [by_regime_label[r].get("ambiguous", 0) for r in regimes]

    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(regimes))
    ax.bar(x, useful, label="reliable_useful")
    ax.bar(x, amb, bottom=useful, label="ambiguous")
    ax.set_xticks(x)
    ax.set_xticklabels(regimes, rotation=25, ha="right")
    ax.legend()
    ax.set_title("Manual review labels by packet regime")
    fig.tight_layout()
    fig.savefig(plots / "labels_by_regime.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    rates = [(useful_by_band[b][0] / useful_by_band[b][1]) if useful_by_band[b][1] else 0 for b in bands]
    ax.bar(range(len(bands)), rates)
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels(bands, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("fraction reliable_useful")
    ax.set_title("Human reliable_useful rate by model score stratum")
    fig.tight_layout()
    fig.savefig(plots / "human_useful_rate_by_score_stratum.png", dpi=120)
    plt.close(fig)

    top_classes = sorted(by_class_label.keys(), key=lambda c: -sum(by_class_label[c].values()))[:8]
    fig, ax = plt.subplots(figsize=(9, 4))
    uc = [by_class_label[c].get("reliable_useful", 0) / sum(by_class_label[c].values()) for c in top_classes]
    ax.barh(top_classes[::-1], uc[::-1])
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("fraction reliable_useful")
    ax.set_title("Human reliable_useful rate by proposal class (top classes)")
    fig.tight_layout()
    fig.savefig(plots / "human_useful_rate_by_class.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    probs = [float(m["prob_reliable"]) for m in merged]
    cols = ["#2ca02c" if m.get("reviewer_label") == "reliable_useful" else "#ff7f0e" for m in merged]
    ax.scatter(range(len(probs)), probs, c=cols, alpha=0.8)
    ax.axhline(TAU, color="red", linestyle="--", label="tau_packaged")
    ax.axhline(0.65, color="orange", linestyle=":", label="0.65")
    ax.axhline(0.5, color="green", linestyle=":", label="0.5")
    ax.set_xlabel("event index (packet order)")
    ax.set_ylabel("prob_reliable")
    ax.legend(fontsize=8)
    ax.set_title("prob_reliable (green=useful, orange=other)")
    fig.tight_layout()
    fig.savefig(plots / "prob_distribution_by_human_label.png", dpi=120)
    plt.close(fig)

    print(f"wrote {out}")


if __name__ == "__main__":
    main()
