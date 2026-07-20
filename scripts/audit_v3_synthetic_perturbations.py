#!/usr/bin/env python3
"""Synthetic perturbation audit of the v3 label rule system.

Reads the v3-enriched label-input manifest and, without mutating any
on-disk file, applies a small catalogue of deterministic synthetic
perturbations to each row, reruns `assign_proxy_label_v3` from
`training/labels/generate_reliability_labels.py`, and measures how the
rule system responds (target-level transitions, rule-id transitions,
class-group sensitivity, fragile/robust cases).

This is a SANITY CHECK before v3 label JSONL generation. It:
  - never writes any label JSONL,
  - never edits the spec,
  - never touches the enriched or original paired manifests,
  - never changes active configs, thresholds, or cleanup knobs.

Usage:
    python3 scripts/audit_v3_synthetic_perturbations.py \
        --manifest data/paired/dino_mask2former/v3_label_inputs/proposal_paired_manifest_v3_enriched.jsonl \
        --spec configs/label_spec_reliability_v3.yaml \
        --out-dir data/paired/dino_mask2former/v3_label_inputs/synthetic_perturbation_audit \
        [--limit N] [--seed 0]

See PROJECT_STATE.md / AGENT_HANDOFF.md for project-control context.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

_THIS = Path(__file__).resolve()
_ROOT = _THIS.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import yaml  # noqa: E402

from training.labels.generate_reliability_labels import (  # noqa: E402
    assign_proxy_label_v3,
    _class_group_for_v3,
)

SCRIPT_VERSION = "v3_synthetic_perturbation_audit_v1"

TARGET_ORDINAL: Dict[str, int] = {
    "not_useful": 0,
    "ambiguous": 1,
    "useful_degraded": 2,
    "useful_clear": 3,
}

PERTURBATIONS: List[str] = [
    "baseline",
    "detector_score_x0p8",
    "detector_score_x0p6",
    "detector_score_x0p4",
    "iou_x0p5",
    "water_frac_x0p5",
    "frame_water_low",
    "frame_water_high",
    "force_cross_modal_conflict",
    "force_useful_degraded_scene",
    "thin_structure_iou_zero",
    "severe_all",
]


def _mul(v: Any, factor: float) -> Any:
    if v is None:
        return None
    try:
        return float(v) * factor
    except (TypeError, ValueError):
        return v


def _cap_max(v: Any, cap: float) -> Any:
    if v is None:
        return cap
    try:
        return min(float(v), cap)
    except (TypeError, ValueError):
        return cap


def _cap_min(v: Any, floor: float) -> Any:
    if v is None:
        return floor
    try:
        return max(float(v), floor)
    except (TypeError, ValueError):
        return floor


def apply_perturbation(row: Dict[str, Any], name: str) -> Optional[Dict[str, Any]]:
    """Return a perturbed COPY of row, or None if the perturbation does not
    apply to this row (e.g. thin_structure_iou_zero on a non-thin row)."""
    if name == "baseline":
        return dict(row)
    r = copy.deepcopy(row)

    if name == "detector_score_x0p8":
        r["score"] = _mul(r.get("score"), 0.8)
        return r
    if name == "detector_score_x0p6":
        r["score"] = _mul(r.get("score"), 0.6)
        return r
    if name == "detector_score_x0p4":
        r["score"] = _mul(r.get("score"), 0.4)
        return r
    if name == "iou_x0p5":
        r["iou_water_mask_box"] = _mul(r.get("iou_water_mask_box"), 0.5)
        return r
    if name == "water_frac_x0p5":
        r["water_frac_inside_box"] = _mul(r.get("water_frac_inside_box"), 0.5)
        return r
    if name == "frame_water_low":
        r["frame_water_area_frac"] = _cap_max(r.get("frame_water_area_frac"), 0.04)
        return r
    if name == "frame_water_high":
        r["frame_water_area_frac"] = _cap_min(r.get("frame_water_area_frac"), 0.96)
        return r
    if name == "force_cross_modal_conflict":
        r["cross_modal_conflict"] = True
        r["agreement_bucket"] = "cross_modal_conflict"
        r["cross_modal_consistency_score"] = min(
            float(r.get("cross_modal_consistency_score") or 1.0), 0.15
        )
        r["cross_modal_uncertainty_score"] = max(
            float(r.get("cross_modal_uncertainty_score") or 0.0), 0.85
        )
        r["primary_diagnostic_category"] = "cross_modal_conflict"
        existing = str(r.get("diagnostic_flags") or "")
        tokens = [t for t in existing.split("|") if t]
        if "cross_modal_conflict" not in tokens:
            tokens.append("cross_modal_conflict")
        r["diagnostic_flags"] = "|".join(sorted(set(tokens)))
        return r
    if name == "force_useful_degraded_scene":
        r["useful_degraded_scene"] = True
        r["primary_diagnostic_category"] = "useful_degraded_scene"
        existing = str(r.get("diagnostic_flags") or "")
        tokens = [t for t in existing.split("|") if t]
        if "useful_degraded_scene" not in tokens:
            tokens.append("useful_degraded_scene")
        r["diagnostic_flags"] = "|".join(sorted(set(tokens)))
        r["cross_modal_uncertainty_score"] = max(
            float(r.get("cross_modal_uncertainty_score") or 0.0), 0.7
        )
        return r
    if name == "thin_structure_iou_zero":
        if str(r.get("class_overlap_bucket") or "") != "thin_structure_low_iou_expected":
            return None
        r["iou_water_mask_box"] = 0.0
        r["water_frac_inside_box"] = _cap_max(r.get("water_frac_inside_box"), 0.05)
        r["thin_structure_low_iou_expected"] = True
        if r.get("agreement_bucket") not in ("expected_geometry", "plausible_degraded"):
            r["agreement_bucket"] = "plausible_degraded"
        return r
    if name == "severe_all":
        r["score"] = _mul(r.get("score"), 0.4)
        r["iou_water_mask_box"] = _mul(r.get("iou_water_mask_box"), 0.25)
        r["water_frac_inside_box"] = _mul(r.get("water_frac_inside_box"), 0.25)
        r["cross_modal_conflict"] = True
        r["agreement_bucket"] = "cross_modal_conflict"
        r["cross_modal_consistency_score"] = min(
            float(r.get("cross_modal_consistency_score") or 1.0), 0.10
        )
        r["cross_modal_uncertainty_score"] = max(
            float(r.get("cross_modal_uncertainty_score") or 0.0), 0.90
        )
        return r
    raise ValueError(f"unknown perturbation: {name}")


def _ordinal(level: str) -> int:
    return TARGET_ORDINAL.get(level, 1)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest",
        default=str(_ROOT / "data/paired/dino_mask2former/v3_label_inputs/proposal_paired_manifest_v3_enriched.jsonl"),
    )
    ap.add_argument(
        "--spec",
        default=str(_ROOT / "configs/label_spec_reliability_v3.yaml"),
    )
    ap.add_argument(
        "--out-dir",
        default=str(_ROOT / "data/paired/dino_mask2former/v3_label_inputs/synthetic_perturbation_audit"),
    )
    ap.add_argument("--limit", default=None, help="int or 'all' (default: all)")
    ap.add_argument("--seed", type=int, default=0, help="reserved; perturbations are deterministic")
    args = ap.parse_args()

    manifest_path = Path(args.manifest).resolve()
    spec_path = Path(args.spec).resolve()
    out_dir = Path(args.out_dir).resolve()
    tables_dir = out_dir / "tables"
    plots_dir = out_dir / "plots"
    for d in (out_dir, tables_dir, plots_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Parse --limit
    limit: Optional[int]
    if args.limit is None or str(args.limit).lower() == "all":
        limit = None
    else:
        limit = int(args.limit)

    spec_sha = _file_sha256(spec_path)
    manifest_sha = _file_sha256(manifest_path)
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = yaml.safe_load(f)

    # Read rows
    rows: List[Dict[str, Any]] = []
    with open(manifest_path, "r", encoding="utf-8") as mf:
        for i, line in enumerate(mf):
            if limit is not None and i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    n_rows = len(rows)
    print(f"[audit_v3_synth] loaded {n_rows} rows from {manifest_path}")

    # Baseline assignment
    baseline_results: List[Dict[str, Any]] = []
    baseline_target_hist: Counter = Counter()
    baseline_rule_hist: Counter = Counter()
    baseline_group_hist: Counter = Counter()
    for row in rows:
        res = assign_proxy_label_v3(row, spec)
        baseline_results.append(res)
        baseline_target_hist[res["target_level"]] += 1
        baseline_rule_hist[res["rule_id"]] += 1
        baseline_group_hist[res["class_group"]] += 1

    # Perturbations
    per_perturb_summary: Dict[str, Dict[str, Any]] = {}
    rule_transition_counts: Dict[str, Dict[Tuple[str, str], int]] = {}
    target_transition_counts: Dict[str, Dict[Tuple[str, str], int]] = {}
    per_group_sensitivity: Dict[str, Dict[str, Dict[str, int]]] = {}
    examples_sink: List[Dict[str, Any]] = []
    fragile_sink: List[Dict[str, Any]] = []
    robust_sink: List[Dict[str, Any]] = []
    suspicious_sink: List[Dict[str, Any]] = []

    for pert in PERTURBATIONS:
        if pert == "baseline":
            continue
        per_perturb_summary[pert] = {
            "n_rows_tested": 0,
            "n_rows_skipped_not_applicable": 0,
            "n_rows_changed_target_level": 0,
            "n_rows_changed_rule_id": 0,
            "n_rows_downgraded": 0,
            "n_rows_upgraded": 0,
            "n_rows_changed_by_2plus_levels": 0,
            "perturbed_target_level_hist": Counter(),
            "perturbed_rule_hist": Counter(),
        }
        rule_transition_counts[pert] = Counter()
        target_transition_counts[pert] = Counter()
        per_group_sensitivity[pert] = defaultdict(lambda: defaultdict(int))

        for i, row in enumerate(rows):
            perturbed = apply_perturbation(row, pert)
            if perturbed is None:
                per_perturb_summary[pert]["n_rows_skipped_not_applicable"] += 1
                continue
            per_perturb_summary[pert]["n_rows_tested"] += 1
            res_b = baseline_results[i]
            res_p = assign_proxy_label_v3(perturbed, spec)

            tb, tp = res_b["target_level"], res_p["target_level"]
            rb, rp = res_b["rule_id"], res_p["rule_id"]
            cg = res_b["class_group"]

            per_perturb_summary[pert]["perturbed_target_level_hist"][tp] += 1
            per_perturb_summary[pert]["perturbed_rule_hist"][rp] += 1
            target_transition_counts[pert][(tb, tp)] += 1
            if rb != rp:
                rule_transition_counts[pert][(rb, rp)] += 1
                per_perturb_summary[pert]["n_rows_changed_rule_id"] += 1

            if tb != tp:
                per_perturb_summary[pert]["n_rows_changed_target_level"] += 1
                per_group_sensitivity[pert][cg]["changed"] += 1
                delta = _ordinal(tp) - _ordinal(tb)
                if delta < 0:
                    per_perturb_summary[pert]["n_rows_downgraded"] += 1
                    per_group_sensitivity[pert][cg]["downgraded"] += 1
                elif delta > 0:
                    per_perturb_summary[pert]["n_rows_upgraded"] += 1
                    per_group_sensitivity[pert][cg]["upgraded"] += 1
                if abs(delta) >= 2:
                    per_perturb_summary[pert]["n_rows_changed_by_2plus_levels"] += 1
            else:
                per_group_sensitivity[pert][cg]["unchanged"] += 1

            # Fragile: useful_* becoming not_useful under MILD perturbation
            if pert in ("detector_score_x0p8", "iou_x0p5", "water_frac_x0p5") and tb in (
                "useful_clear", "useful_degraded"
            ) and tp == "not_useful":
                fragile_sink.append({
                    "perturbation": pert,
                    "row_index": i,
                    "bag_id": row.get("bag_id"),
                    "frame_id": row.get("frame_id"),
                    "proposal_index": row.get("proposal_index"),
                    "class_name": row.get("proposal_class_name"),
                    "class_group": cg,
                    "baseline_target": tb,
                    "baseline_rule": rb,
                    "perturbed_target": tp,
                    "perturbed_rule": rp,
                })
            # Robust: thin_structure remaining useful_degraded under iou_zero
            if pert == "thin_structure_iou_zero" and tb == "useful_degraded" and tp == "useful_degraded":
                robust_sink.append({
                    "perturbation": pert,
                    "row_index": i,
                    "bag_id": row.get("bag_id"),
                    "frame_id": row.get("frame_id"),
                    "class_name": row.get("proposal_class_name"),
                    "class_group": cg,
                    "baseline_rule": rb,
                    "perturbed_rule": rp,
                })
            # Suspicious: not_useful -> useful_*
            if tb == "not_useful" and tp in ("useful_clear", "useful_degraded"):
                suspicious_sink.append({
                    "perturbation": pert,
                    "row_index": i,
                    "bag_id": row.get("bag_id"),
                    "frame_id": row.get("frame_id"),
                    "class_name": row.get("proposal_class_name"),
                    "class_group": cg,
                    "baseline_rule": rb,
                    "perturbed_rule": rp,
                    "baseline_target": tb,
                    "perturbed_target": tp,
                })

            # Keep a few example rows per perturbation×transition for qualitative look.
            if tb != tp and len([
                e for e in examples_sink
                if e["perturbation"] == pert and e["transition"] == f"{tb}->{tp}"
            ]) < 3:
                examples_sink.append({
                    "perturbation": pert,
                    "transition": f"{tb}->{tp}",
                    "bag_id": row.get("bag_id"),
                    "frame_id": row.get("frame_id"),
                    "proposal_index": row.get("proposal_index"),
                    "class_name": row.get("proposal_class_name"),
                    "class_group": cg,
                    "baseline_rule": rb,
                    "perturbed_rule": rp,
                    "score_base": row.get("score"),
                    "score_perturbed": perturbed.get("score"),
                    "iou_base": row.get("iou_water_mask_box"),
                    "iou_perturbed": perturbed.get("iou_water_mask_box"),
                    "wf_base": row.get("water_frac_inside_box"),
                    "wf_perturbed": perturbed.get("water_frac_inside_box"),
                    "frame_wf_base": row.get("frame_water_area_frac"),
                    "frame_wf_perturbed": perturbed.get("frame_water_area_frac"),
                })

    # -------- Write CSVs ----------------------------------------------------
    with (tables_dir / "baseline_rule_distribution.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rule_id", "n"])
        for k, v in sorted(baseline_rule_hist.items(), key=lambda kv: -kv[1]):
            w.writerow([k, v])

    with (tables_dir / "perturbation_transition_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "perturbation", "n_rows_tested", "n_rows_skipped_not_applicable",
            "n_rows_changed_target_level", "n_rows_changed_rule_id",
            "n_rows_downgraded", "n_rows_upgraded", "n_rows_changed_by_2plus_levels",
            "target_useful_clear", "target_useful_degraded", "target_ambiguous", "target_not_useful",
        ])
        for pert in PERTURBATIONS:
            if pert == "baseline":
                continue
            s = per_perturb_summary[pert]
            th = s["perturbed_target_level_hist"]
            w.writerow([
                pert, s["n_rows_tested"], s["n_rows_skipped_not_applicable"],
                s["n_rows_changed_target_level"], s["n_rows_changed_rule_id"],
                s["n_rows_downgraded"], s["n_rows_upgraded"], s["n_rows_changed_by_2plus_levels"],
                th.get("useful_clear", 0), th.get("useful_degraded", 0),
                th.get("ambiguous", 0), th.get("not_useful", 0),
            ])

    with (tables_dir / "perturbation_by_class_group.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "perturbation", "class_group",
            "n_unchanged", "n_changed", "n_downgraded", "n_upgraded",
        ])
        for pert in PERTURBATIONS:
            if pert == "baseline":
                continue
            grp = per_group_sensitivity[pert]
            for cg, d in sorted(grp.items()):
                w.writerow([
                    pert, cg,
                    d.get("unchanged", 0), d.get("changed", 0),
                    d.get("downgraded", 0), d.get("upgraded", 0),
                ])

    with (tables_dir / "perturbation_by_rule.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["perturbation", "baseline_rule", "perturbed_rule", "n"])
        for pert, counts in rule_transition_counts.items():
            for (rb, rp), n in sorted(counts.items(), key=lambda kv: -kv[1]):
                w.writerow([pert, rb, rp, n])

    with (tables_dir / "perturbation_examples.csv").open("w", encoding="utf-8", newline="") as f:
        cols = [
            "perturbation", "transition", "bag_id", "frame_id", "proposal_index",
            "class_name", "class_group", "baseline_rule", "perturbed_rule",
            "score_base", "score_perturbed",
            "iou_base", "iou_perturbed",
            "wf_base", "wf_perturbed",
            "frame_wf_base", "frame_wf_perturbed",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for ex in examples_sink:
            w.writerow(ex)

    with (tables_dir / "fragile_cases.csv").open("w", encoding="utf-8", newline="") as f:
        cols = [
            "perturbation", "row_index", "bag_id", "frame_id", "proposal_index",
            "class_name", "class_group", "baseline_target", "baseline_rule",
            "perturbed_target", "perturbed_rule",
        ]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for ex in fragile_sink:
            w.writerow(ex)

    with (tables_dir / "robust_cases.csv").open("w", encoding="utf-8", newline="") as f:
        cols = ["perturbation", "row_index", "bag_id", "frame_id", "class_name", "class_group",
                "baseline_rule", "perturbed_rule"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for ex in robust_sink:
            w.writerow(ex)

    with (tables_dir / "suspicious_cases.csv").open("w", encoding="utf-8", newline="") as f:
        cols = ["perturbation", "row_index", "bag_id", "frame_id", "class_name", "class_group",
                "baseline_rule", "perturbed_rule", "baseline_target", "perturbed_target"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for ex in suspicious_sink:
            w.writerow(ex)

    # -------- Plots (matplotlib if available; skip gracefully) --------------
    try:
        import matplotlib  # noqa: E402

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: E402
    except ImportError:
        plt = None  # type: ignore

    if plt is not None:
        # 1) Per-perturbation target distribution vs baseline
        labels = ["useful_clear", "useful_degraded", "ambiguous", "not_useful"]
        baseline_row = [baseline_target_hist.get(x, 0) for x in labels]
        others = [p for p in PERTURBATIONS if p != "baseline"]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        import numpy as np  # noqa: E402

        x = np.arange(len(labels))
        width = 0.06
        ax.bar(x - width * (len(others) / 2.0 + 0.5), baseline_row, width=width, label="baseline")
        for j, pert in enumerate(others):
            th = per_perturb_summary[pert]["perturbed_target_level_hist"]
            ax.bar(
                x + width * (j - len(others) / 2.0 + 0.5),
                [th.get(lab, 0) for lab in labels],
                width=width, label=pert,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("n rows")
        ax.set_title("v3 target-level distribution under synthetic perturbations")
        ax.legend(fontsize=6, loc="upper right", ncol=2)
        fig.tight_layout()
        fig.savefig(plots_dir / "target_level_by_perturbation.png", dpi=120)
        plt.close(fig)

        # 2) class-group sensitivity (changed %)
        fig, ax = plt.subplots(figsize=(11, 4.5))
        groups = ["structure_over_water", "watercraft", "thin_structure",
                  "shoreline_context", "human_or_dock_context", "generic_other"]
        xs = np.arange(len(others))
        for g_idx, g in enumerate(groups):
            vals: List[float] = []
            for pert in others:
                grp = per_group_sensitivity[pert].get(g, {})
                total = grp.get("changed", 0) + grp.get("unchanged", 0)
                pct = 100.0 * grp.get("changed", 0) / total if total else 0.0
                vals.append(pct)
            ax.plot(xs, vals, marker="o", label=g)
        ax.set_xticks(xs)
        ax.set_xticklabels(others, rotation=35, ha="right", fontsize=7)
        ax.set_ylabel("% rows whose target_level changed")
        ax.set_title("Class-group sensitivity to perturbations (baseline → perturbed)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(plots_dir / "class_group_sensitivity.png", dpi=120)
        plt.close(fig)

    # -------- Machine-readable summary --------------------------------------
    def counter_to_dict(c: Counter) -> Dict[str, int]:
        return dict(c)

    summary: Dict[str, Any] = {
        "schema_version": SCRIPT_VERSION,
        "manifest_path": os.path.relpath(str(manifest_path), str(_ROOT)),
        "manifest_sha256": manifest_sha,
        "spec_path": os.path.relpath(str(spec_path), str(_ROOT)),
        "spec_sha256": spec_sha,
        "n_rows_loaded": n_rows,
        "target_ordinal_scale": TARGET_ORDINAL,
        "baseline": {
            "target_level_hist": counter_to_dict(baseline_target_hist),
            "rule_id_hist": counter_to_dict(baseline_rule_hist),
            "class_group_hist": counter_to_dict(baseline_group_hist),
        },
        "perturbations": {},
    }
    for pert in PERTURBATIONS:
        if pert == "baseline":
            continue
        s = per_perturb_summary[pert]
        summary["perturbations"][pert] = {
            "n_rows_tested": s["n_rows_tested"],
            "n_rows_skipped_not_applicable": s["n_rows_skipped_not_applicable"],
            "n_rows_changed_target_level": s["n_rows_changed_target_level"],
            "n_rows_changed_rule_id": s["n_rows_changed_rule_id"],
            "n_rows_downgraded": s["n_rows_downgraded"],
            "n_rows_upgraded": s["n_rows_upgraded"],
            "n_rows_changed_by_2plus_levels": s["n_rows_changed_by_2plus_levels"],
            "perturbed_target_level_hist": counter_to_dict(s["perturbed_target_level_hist"]),
            "perturbed_rule_hist": counter_to_dict(s["perturbed_rule_hist"]),
            "target_transitions": {f"{a}->{b}": n for (a, b), n in sorted(target_transition_counts[pert].items())},
            "rule_id_transitions": {f"{a}->{b}": n for (a, b), n in sorted(rule_transition_counts[pert].items(), key=lambda kv: -kv[1])[:30]},
            "class_group_sensitivity": {
                cg: dict(d) for cg, d in per_group_sensitivity[pert].items()
            },
        }
    summary["fragile_cases_count"] = len(fragile_sink)
    summary["robust_cases_count"] = len(robust_sink)
    summary["suspicious_cases_count"] = len(suspicious_sink)
    summary["fragile_cases_are_rows_where_useful_became_not_useful_under_mild_perturbation"] = (
        "perturbations=detector_score_x0p8, iou_x0p5, water_frac_x0p5"
    )
    summary["robust_cases_are_thin_structure_rows_staying_useful_degraded_under_iou_zero"] = (
        "perturbation=thin_structure_iou_zero"
    )
    summary["suspicious_cases_are_not_useful_becoming_useful_any_perturbation"] = True

    with (out_dir / "synthetic_perturbation_audit_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[audit_v3_synth] wrote summary -> {out_dir / 'synthetic_perturbation_audit_summary.json'}")
    print(f"[audit_v3_synth] wrote tables  -> {tables_dir}")
    print(f"[audit_v3_synth] wrote plots   -> {plots_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
