#!/usr/bin/env python3
"""Export a v3 label-input manifest enriched with cross-modal audit fields.

This script reads the ordinary paired manifest + its aligned records and
writes a NEW manifest JSONL that v3 can consume without reserved-missing
skips. It:

  - preserves every original manifest field,
  - adds the v3 required fields (`proposal_class_name`,
    `frame_water_area_frac`, `box_area_frac_of_frame`) by reading the
    aligned record JSON,
  - adds the reserved cross-modal audit fields
    (`class_overlap_bucket`, `agreement_bucket`,
    `cross_modal_consistency_score`, `cross_modal_uncertainty_score`,
    `event_instability_score`, `primary_diagnostic_category`,
    `diagnostic_flags`, `useful_degraded_scene`, `cross_modal_conflict`,
    `thin_structure_low_iou_expected`, `proxy_semantics_gap_candidate`)
    by reusing the EXACT heuristics from
    `scripts/audit_cross_modal_consistency.py` (`class_overlap_bucket`,
    `heuristic_consistency_uncertainty`, `assign_diagnostics`),
  - never overwrites the original manifest,
  - never generates any label JSONL,
  - records every unfilled field in the per-row output and in the report.

Caveat vs the run-time audit: the paired manifest's aligned records do
NOT carry `dino_proposal_cleanup_stats` (only the characterize run's
events.jsonl did). As a result `n_raw` / `n_kept` / `n_suppressed` /
`suppression_ratio` are unknown on this manifest. The
`event_instability_score` falls back to a version driven by mask
fragmentation + water-extreme signals only; the report records this.

Usage:
    python3 scripts/export_v3_label_input_manifest.py \
        [--manifest data/paired/dino_mask2former/proposal_paired_manifest.jsonl] \
        [--out-dir  data/paired/dino_mask2former/v3_label_inputs] \
        [--limit N] [--skip-mask-png]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_THIS = Path(__file__).resolve()
_ROOT = _THIS.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.audit_cross_modal_consistency import (  # noqa: E402
    TAU,
    class_overlap_bucket,
    heuristic_consistency_uncertainty,
    assign_diagnostics,
    load_mask_metrics,
)

SCRIPT_VERSION = "v3_label_input_manifest_v1"
DEGRADED_BAGS = {"night_bridge", "night_tanker", "dusk_party_glare"}


def _norm_path(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p))


def _resolve_under_root(p: str, root: Path) -> str:
    if not p:
        return p
    if os.path.isabs(p):
        return p
    return str(root / p)


def _load_aligned(arp: str, root: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not arp:
        return None, "manifest_missing_aligned_record_path"
    abs_p = arp if os.path.isabs(arp) else str(root / arp)
    if not os.path.isfile(abs_p):
        return None, f"aligned_record_file_missing:{abs_p}"
    try:
        with open(abs_p, "r", encoding="utf-8") as fh:
            return json.load(fh), None
    except (OSError, json.JSONDecodeError) as e:
        return None, f"aligned_record_load_error:{type(e).__name__}"


def _num(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f):
        return None
    return f


def enrich_row(
    row: Dict[str, Any],
    root: Path,
    mask_cache: Dict[str, Dict[str, Any]],
    skip_mask_png: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return (enriched_row, per_row_diag).

    `per_row_diag` records which fields were populated vs which were
    marked unknown, and includes the root cause string for any gap.
    """
    out = dict(row)
    diag: Dict[str, Any] = {
        "aligned_load_error": None,
        "missing_fields": [],
        "notes": [],
    }

    aligned_doc, load_err = _load_aligned(row.get("aligned_record_path", ""), root)
    if load_err:
        diag["aligned_load_error"] = load_err

    # Required v3 fields
    class_name = row.get("class_name")
    if aligned_doc is not None:
        class_name = ((aligned_doc.get("bbox") or {}).get("class_name")) or class_name
    if class_name is None or class_name == "":
        diag["missing_fields"].append("proposal_class_name")
    else:
        out["proposal_class_name"] = str(class_name)

    frame_wf: Optional[float] = None
    box_area_frac: Optional[float] = None
    iou = _num(row.get("iou_water_mask_box"))
    wf_in = _num(row.get("water_frac_inside_box"))
    dino = _num(row.get("score"))

    mask_path: Optional[str] = None
    mask_metrics: Dict[str, Any] = {
        "mask_png_exists": False,
        "mask_water_area_frac": None,
        "mask_connected_components_water": None,
        "mask_boundary_density": None,
        "mask_fragmentation_proxy": None,
    }

    if aligned_doc is not None:
        ctx = aligned_doc.get("context") or {}
        aln = aligned_doc.get("aligned") or {}
        feat = aln.get("feature_dict") or {}
        summary = ctx.get("summary") or {}
        mi = ctx.get("mask") or {}
        mask_path = mi.get("path")

        box_area_frac = _num(feat.get("box_area_frac_of_frame"))
        frame_wf = _num(summary.get("water_area_frac"))
        if iou is None:
            iou = _num(aln.get("iou_water_mask_box"))
        if wf_in is None:
            wf_in = _num(aln.get("water_frac_inside_box"))
        if dino is None:
            dino = _num((aligned_doc.get("bbox") or {}).get("score"))

        if not skip_mask_png and mask_path and os.path.isfile(mask_path):
            mask_metrics = load_mask_metrics(mask_path, mask_cache)
        else:
            mask_metrics["mask_png_exists"] = bool(mask_path and os.path.isfile(mask_path))
            mask_metrics["mask_water_area_frac"] = frame_wf

    if frame_wf is None:
        diag["missing_fields"].append("frame_water_area_frac")
    else:
        out["frame_water_area_frac"] = float(frame_wf)
    if box_area_frac is None:
        diag["missing_fields"].append("box_area_frac_of_frame")
    else:
        out["box_area_frac_of_frame"] = float(box_area_frac)

    # Detector-side summary fields (not present on this manifest — recorded)
    out["n_raw"] = None
    out["n_kept"] = None
    out["n_suppressed"] = None
    out["suppression_ratio"] = None
    diag["notes"].append(
        "dino_proposal_cleanup_stats not carried by manifest aligned records; n_raw/n_kept/n_suppressed left null"
    )

    # Cross-modal reserved fields
    bucket = class_overlap_bucket(str(class_name or ""))
    out["class_overlap_bucket"] = bucket
    out["thin_structure_low_iou_expected"] = bool(bucket == "thin_structure_low_iou_expected")

    d_in = float(dino) if dino is not None else 0.0
    i_in = float(iou) if iou is not None else 0.0
    w_in = float(wf_in) if wf_in is not None else 0.0

    cons, unc, agr = heuristic_consistency_uncertainty(d_in, i_in, w_in, bucket)
    out["cross_modal_consistency_score"] = float(cons)
    out["cross_modal_uncertainty_score"] = float(unc)
    out["agreement_bucket"] = agr

    # event_instability_score — manifest-variant: no cleanup clutter term
    frag = mask_metrics.get("mask_fragmentation_proxy")
    frag_v = float(frag) if frag is not None else 0.0
    wf_fv = mask_metrics.get("mask_water_area_frac")
    if wf_fv is None:
        wf_fv = frame_wf if frame_wf is not None else 0.5
    wf_fv = float(wf_fv)
    water_extreme = 1.0 if (wf_fv < 0.06 or wf_fv > 0.94) else 0.0
    inst = max(0.0, min(1.0, 0.5 * min(1.0, frag_v / 10.0) + 0.5 * water_extreme))
    out["event_instability_score"] = float(inst)
    out["proposal_clutter_score"] = None  # unknown without cleanup stats
    out["segmenter_fragmentation_score"] = float(min(1.0, frag_v / 12.0)) if frag_v else 0.0
    out["water_mask_extreme_score"] = float(water_extreme)
    out["mask_fragmentation_proxy"] = mask_metrics.get("mask_fragmentation_proxy")
    out["mask_connected_components_water"] = mask_metrics.get("mask_connected_components_water")
    out["mask_boundary_density"] = mask_metrics.get("mask_boundary_density")

    # Diagnostics — feed assign_diagnostics with the same keys it expects.
    # No packaged prob_reliable available here (pre-model label-input
    # manifest); leave prob_reliable=0 and reliable=False so the branch
    # that flags "high trust" does not fire. This is a manifest-level
    # preparation, not a runtime decision.
    diag_in = {
        "prob_reliable": 0.0,
        "reliable": False,
        "detector_score": d_in,
        "iou_water_mask_box": i_in,
        "water_frac_inside_box": w_in,
        "class_overlap_bucket": bucket,
        "suppression_ratio": 0.0,
        "n_raw": 0.0,
        "mask_fragmentation_proxy": frag_v,
        "frame_water_area_frac": wf_fv,
        "bag_id": row.get("bag_id", ""),
        "cross_modal_consistency_score": cons,
        "event_instability_score": inst,
        "reviewer_label": "",
        "aligned_load_error": diag["aligned_load_error"],
    }
    primary, flags, _ = assign_diagnostics(diag_in)
    # assign_diagnostics uses prob_reliable to set proxy_semantics_gap_candidate
    # and both_good_model_low. With prob_reliable=0 these fire spuriously —
    # proxy vs model gap is a RUNTIME property, not a manifest property.
    # Strip both flags and recompute the primary category from the remaining
    # flags using the same priority order as assign_diagnostics.
    flags = [f for f in flags if f not in ("proxy_semantics_gap_candidate", "both_good_model_low")]
    degraded_bag = row.get("bag_id") in DEGRADED_BAGS
    if "insufficient_evidence" in flags:
        primary = "insufficient_evidence"
    elif "cross_modal_conflict" in flags and "thin_structure_low_iou_expected" not in flags:
        primary = "cross_modal_conflict"
    elif "segmenter_weak" in flags:
        primary = "segmenter_weak"
    elif "detector_weak" in flags and "thin_structure_low_iou_expected" not in flags:
        primary = "detector_weak"
    elif "useful_degraded_scene" in flags or (degraded_bag and inst > 0.55):
        primary = "useful_degraded_scene"
    elif "detector_clutter_pressure" in flags:
        primary = "detector_cluttered"
    elif bucket == "thin_structure_low_iou_expected":
        primary = "expected_thin_structure_geometry"
    else:
        primary = "plausible_moderate_mismatch"

    out["primary_diagnostic_category"] = primary
    out["diagnostic_flags"] = "|".join(sorted(set(flags)))
    out["cross_modal_conflict"] = bool("cross_modal_conflict" in flags)
    # useful_degraded_scene: follows the audit flag, plus a degraded-bag
    # + instability heuristic so that v3 rules can read it without a
    # runtime probability.
    uds = bool("useful_degraded_scene" in flags) or (
        degraded_bag and (inst >= 0.55 or water_extreme >= 1.0)
    )
    out["useful_degraded_scene"] = bool(uds)
    # proxy_semantics_gap_candidate — strictly a runtime property. Always
    # False at manifest time; a future step that joins a model prob_reliable
    # in can populate it.
    out["proxy_semantics_gap_candidate"] = False

    # Provenance — keep small so manifest rows stay readable
    out["v3_enrichment_provenance"] = {
        "schema_version": SCRIPT_VERSION,
        "aligned_load_error": diag["aligned_load_error"],
        "missing_required_fields": list(diag["missing_fields"]),
        "notes": list(diag["notes"]),
        "mask_png_metrics_used": bool(
            (mask_metrics.get("mask_connected_components_water") is not None)
            or (mask_metrics.get("mask_fragmentation_proxy") is not None)
        ),
        "class_overlap_bucket_rule": "class_overlap_bucket() from scripts/audit_cross_modal_consistency.py",
        "consistency_rule": "heuristic_consistency_uncertainty() from scripts/audit_cross_modal_consistency.py",
        "diagnostics_rule": "assign_diagnostics() from scripts/audit_cross_modal_consistency.py",
        "caveats": [
            "prob_reliable=0 and reliable=False (no runtime scores at manifest time)",
            "n_raw/n_kept/n_suppressed unknown on this manifest; clutter term dropped from event_instability_score",
            "proxy_semantics_gap_candidate and both_good_model_low stripped from flags; they require a runtime prob_reliable and are False at manifest time",
        ],
    }
    return out, diag


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--manifest",
        default=str(_ROOT / "data/paired/dino_mask2former/proposal_paired_manifest.jsonl"),
    )
    ap.add_argument(
        "--out-dir",
        default=str(_ROOT / "data/paired/dino_mask2former/v3_label_inputs"),
    )
    ap.add_argument(
        "--out-name",
        default="proposal_paired_manifest_v3_enriched.jsonl",
    )
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-mask-png", action="store_true")
    args = ap.parse_args()

    manifest_path = Path(args.manifest).resolve()
    out_dir = Path(args.out_dir).resolve()
    tables_dir = out_dir / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / args.out_name

    if manifest_path.resolve() == out_jsonl.resolve():
        raise SystemExit("Refusing to overwrite the original manifest")

    mask_cache: Dict[str, Dict[str, Any]] = {}
    rows_in = 0
    rows_out = 0
    load_errors: Counter = Counter()
    field_pop: Counter = Counter()
    field_mis: Counter = Counter()
    bucket_hist: Counter = Counter()
    primary_hist: Counter = Counter()
    agreement_hist: Counter = Counter()
    conflict_hist: Counter = Counter()
    missing_examples: List[Dict[str, Any]] = []

    tracked_fields = [
        "proposal_class_name",
        "frame_water_area_frac",
        "box_area_frac_of_frame",
        "class_overlap_bucket",
        "agreement_bucket",
        "cross_modal_consistency_score",
        "cross_modal_uncertainty_score",
        "event_instability_score",
        "primary_diagnostic_category",
        "diagnostic_flags",
        "useful_degraded_scene",
        "cross_modal_conflict",
        "thin_structure_low_iou_expected",
        "proxy_semantics_gap_candidate",
    ]

    with open(manifest_path, "r", encoding="utf-8") as mf, open(out_jsonl, "w", encoding="utf-8") as of:
        for i, line in enumerate(mf):
            if args.limit is not None and i >= args.limit:
                break
            line = line.strip()
            if not line:
                continue
            rows_in += 1
            row = json.loads(line)
            enriched, diag = enrich_row(row, _ROOT, mask_cache, args.skip_mask_png)

            if diag["aligned_load_error"]:
                load_errors[diag["aligned_load_error"].split(":", 1)[0]] += 1

            for f in tracked_fields:
                if f in enriched and enriched[f] not in (None, ""):
                    field_pop[f] += 1
                else:
                    field_mis[f] += 1

            bucket_hist[enriched.get("class_overlap_bucket", "unknown")] += 1
            primary_hist[enriched.get("primary_diagnostic_category", "unknown")] += 1
            agreement_hist[enriched.get("agreement_bucket", "unknown")] += 1
            conflict_hist[
                "cross_modal_conflict" if enriched.get("cross_modal_conflict") else "no_conflict"
            ] += 1

            if diag["missing_fields"] and len(missing_examples) < 20:
                missing_examples.append({
                    "row_index": i,
                    "bag_id": enriched.get("bag_id"),
                    "frame_id": enriched.get("frame_id"),
                    "proposal_index": enriched.get("proposal_index"),
                    "missing_fields": list(diag["missing_fields"]),
                    "aligned_load_error": diag["aligned_load_error"],
                })

            of.write(json.dumps(enriched) + "\n")
            rows_out += 1

    # Report
    report = {
        "schema_version": SCRIPT_VERSION,
        "input_manifest": os.path.relpath(str(manifest_path), str(_ROOT)),
        "output_manifest": os.path.relpath(str(out_jsonl), str(_ROOT)),
        "n_rows_total_input": rows_in,
        "n_rows_written": rows_out,
        "field_populated_counts": dict(field_pop),
        "field_missing_counts": dict(field_mis),
        "class_overlap_bucket_hist": dict(bucket_hist),
        "agreement_bucket_hist": dict(agreement_hist),
        "primary_diagnostic_hist": dict(primary_hist),
        "cross_modal_conflict_hist": dict(conflict_hist),
        "aligned_load_error_hist": dict(load_errors),
        "missing_field_examples": missing_examples,
        "caveats": [
            "prob_reliable / reliable are not available at manifest time; diagnostics derived without runtime scores.",
            "dino_proposal_cleanup_stats are not on this manifest's aligned records; suppression / clutter terms are null or zero and event_instability_score falls back to mask-fragmentation + water-extreme heuristics only.",
            "proxy_semantics_gap_candidate requires a model prob_reliable to be meaningful; left False at manifest time for all rows.",
            "both_good_model_low similarly requires a runtime prob_reliable and is stripped at manifest time before the primary_diagnostic_category priority cascade.",
        ],
        "tau_packaged_constant_unchanged": TAU,
    }
    (out_dir / "v3_enriched_manifest_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    # Optional tables
    with (tables_dir / "field_coverage.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["field", "populated", "missing", "total"])
        for fld in tracked_fields:
            w.writerow([fld, field_pop.get(fld, 0), field_mis.get(fld, 0), rows_out])
    with (tables_dir / "diagnostic_category_counts.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["primary_diagnostic_category", "n"])
        for k, v in sorted(primary_hist.items(), key=lambda kv: -kv[1]):
            w.writerow([k, v])
    with (tables_dir / "class_overlap_bucket_counts.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class_overlap_bucket", "n"])
        for k, v in sorted(bucket_hist.items(), key=lambda kv: -kv[1]):
            w.writerow([k, v])
    with (tables_dir / "missing_field_examples.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row_index", "bag_id", "frame_id", "proposal_index", "missing_fields", "aligned_load_error"])
        for ex in missing_examples:
            w.writerow([
                ex["row_index"], ex.get("bag_id"), ex.get("frame_id"),
                ex.get("proposal_index"),
                "|".join(ex.get("missing_fields") or []),
                ex.get("aligned_load_error") or "",
            ])

    print(f"[export_v3_label_input_manifest] wrote {rows_out} rows -> {out_jsonl}")
    print(f"[export_v3_label_input_manifest] report -> {out_dir / 'v3_enriched_manifest_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
