#!/usr/bin/env python3
"""Validate the v3 label generator against the 25 reviewed crosswalk rows.

This script:
  - loads configs/label_spec_reliability_v3.yaml,
  - reads test/.../v2_human_cross_modal_crosswalk/tables/reviewed_event_crosswalk.csv,
  - converts each CSV row into the shape expected by
    training.labels.generate_reliability_labels.assign_proxy_label_v3,
  - calls the v3 dispatch,
  - compares the produced target_level against a POST-EDIT expected table
    that is encoded inside this script (see `POST_EDIT_EXPECTED`).

Why an in-script expected table?
  The v3_spec_review/tables/v3_rule_pressure_test.csv file contains the
  PRE-edit expected levels (what the draft spec would have emitted BEFORE
  the review's surgical edits). The current spec encodes the POST-edit
  rules (13 rules including R6b; scene-water OR-branch in R3; tightened
  R8 downgrade). This validator records the post-edit expectations inline
  so it can verify the generator reproduces the post-edit pressure-test
  prediction of 25/25 aligned with human labels (per
  V3_SPEC_REVIEW_FINDINGS.md §2.6).

Exit code:
  0 on full match, 1 on any mismatch, 2 on file/IO errors.

Writes nothing. Does not generate any label JSONL.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import yaml

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS_DIR)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from training.labels.generate_reliability_labels import assign_proxy_label_v3  # noqa: E402


# Post-edit expected target levels for the 25 reviewed crosswalk rows. These
# are computed symbolically from configs/label_spec_reliability_v3.yaml AFTER
# the v3 spec review's surgical edits (REC_01/02/03/04/06). See
# test/run_characterize_sixbag_active_20260419/v3_spec_review/
#   V3_SPEC_REVIEW_FINDINGS.md §2.6 for the derivation.
#
# Format: review_id -> (expected_target_level, expected_rule_id)
#
# Note: reserved cross-modal fields (class_overlap_bucket, cross_modal_consistency_score,
# primary_diagnostic_category, diagnostic_flags) ARE present in reviewed_event_crosswalk.csv,
# so R5 class_overlap_bucket_eq and R8 cross_modal_conflict_eq branches CAN evaluate.
POST_EDIT_EXPECTED: Dict[str, Tuple[str, str]] = {
    "DPG_POS_01": ("useful_clear", "R3_structure_over_water_strong"),
    "DPG_POS_02": ("useful_clear", "R3_structure_over_water_strong"),
    "DPG_POS_03": ("useful_clear", "R3_structure_over_water_strong"),
    "DPG_POS_04": ("useful_clear", "R3_structure_over_water_strong"),
    "NB_HI_01":   ("useful_degraded", "R4_structure_over_water_night_degraded"),
    "NB_HI_02":   ("useful_degraded", "R4_structure_over_water_night_degraded"),
    "NB_HI_03":   ("useful_degraded", "R4_structure_over_water_night_degraded"),
    "NB_HI_04":   ("useful_degraded", "R8_shoreline_context_plausible"),
    "NB_HI_05":   ("useful_degraded", "R8_shoreline_context_plausible"),
    "NB_HI_06":   ("useful_degraded", "R8_shoreline_context_plausible"),
    "MPL_LOW_01": ("useful_degraded", "R8_shoreline_context_plausible"),
    "MPL_LOW_02": ("useful_degraded", "R9_human_or_dock_context_harbor"),
    "MPL_LOW_03": ("useful_degraded", "R8_shoreline_context_plausible"),
    "MPL_LOW_04": ("useful_degraded", "R9_human_or_dock_context_harbor"),
    "MPL_LOW_05": ("useful_degraded", "R8_shoreline_context_plausible"),
    "DB_ROPE_01": ("useful_degraded", "R5_thin_structure_low_iou_expected"),
    "DB_ROPE_02": ("useful_degraded", "R5_thin_structure_low_iou_expected"),
    "DB_ROPE_03": ("useful_degraded", "R5_thin_structure_low_iou_expected"),
    "DB_ROPE_04": ("useful_degraded", "R5_thin_structure_low_iou_expected"),
    "NT_ROPE_01": ("useful_degraded", "R5_thin_structure_low_iou_expected"),
    "NT_ROPE_02": ("useful_degraded", "R5_thin_structure_low_iou_expected"),
    "NT_BLD_01":  ("useful_degraded", "R8_shoreline_context_plausible"),
    "NT_BLD_02":  ("useful_degraded", "R8_shoreline_context_plausible"),
    "DM_TAIL_01": ("useful_degraded", "R6b_watercraft_nominal_context_degraded"),
    "DM_TAIL_02": ("useful_degraded", "R8_shoreline_context_plausible"),
}


def _to_float(s: Any) -> Any:
    if s is None or s == "":
        return None
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _csv_row_to_generator_row(rec: Dict[str, str]) -> Dict[str, Any]:
    """Convert a reviewed_event_crosswalk.csv row to the shape the v3
    generator expects. Does NOT invent values; missing columns stay absent.
    """
    row: Dict[str, Any] = {
        "bag_id": rec.get("bag_id"),
        "frame_id": rec.get("frame_id_live") or rec.get("frame_id_manifest"),
        "proposal_index": int(rec["proposal_index"]) if rec.get("proposal_index") not in (None, "") else None,
        "proposal_class_name": rec.get("proposal_class_name"),
    }

    # Required numeric fields
    for src, dst in [
        ("detector_score", "score"),
        ("iou_water_mask_box", "iou_water_mask_box"),
        ("water_frac_inside_box", "water_frac_inside_box"),
        ("frame_water_area_frac", "frame_water_area_frac"),
        ("box_area_frac_of_frame", "box_area_frac_of_frame"),
    ]:
        v = _to_float(rec.get(src))
        if v is not None:
            row[dst] = v

    # Reserved cross-modal fields (present in reviewed_event_crosswalk.csv)
    for src, dst, kind in [
        ("class_overlap_bucket", "class_overlap_bucket", "str"),
        ("agreement_bucket", "agreement_bucket", "str"),
        ("cross_modal_consistency_score", "cross_modal_consistency_score", "num"),
        ("cross_modal_uncertainty_score", "cross_modal_uncertainty_score", "num"),
        ("event_instability_score", "event_instability_score", "num"),
        ("primary_diagnostic_category", "primary_diagnostic_category", "str"),
        ("diagnostic_flags", "diagnostic_flags", "str"),
        ("nearest_manifest_distance", "nearest_manifest_distance", "num"),
    ]:
        raw = rec.get(src)
        if raw is None or raw == "":
            continue
        if kind == "num":
            v = _to_float(raw)
            if v is not None:
                row[dst] = v
        else:
            row[dst] = str(raw)

    # derive cross_modal_conflict bool from diagnostic_flags if present
    flags = row.get("diagnostic_flags")
    if isinstance(flags, str) and "cross_modal_conflict" in flags:
        row["cross_modal_conflict"] = True
    elif isinstance(flags, str):
        row["cross_modal_conflict"] = False

    return row


def run(spec_path: str, csv_path: str, out_csv: str | None, verbose: bool) -> int:
    if not os.path.isfile(spec_path):
        print(f"[validate_v3_generator_on_reviewed_crosswalk] FAIL: spec not found: {spec_path}",
              file=sys.stderr)
        return 2
    if not os.path.isfile(csv_path):
        print(f"[validate_v3_generator_on_reviewed_crosswalk] FAIL: crosswalk CSV not found: {csv_path}",
              file=sys.stderr)
        return 2

    with open(spec_path, "r", encoding="utf-8") as fh:
        spec = yaml.safe_load(fh)

    rows: List[Dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            rows.append(r)

    out_rows: List[Dict[str, Any]] = []
    n_match = 0
    n_mismatch = 0
    mismatches: List[str] = []

    for rec in rows:
        review_id = rec.get("review_id", "")
        gen_row = _csv_row_to_generator_row(rec)
        res = assign_proxy_label_v3(gen_row, spec)

        expected = POST_EDIT_EXPECTED.get(review_id)
        if expected is None:
            continue
        exp_level, exp_rule = expected

        match_level = res["target_level"] == exp_level
        match_rule = res["rule_id"] == exp_rule
        ok = match_level and match_rule
        if ok:
            n_match += 1
        else:
            n_mismatch += 1
            mismatches.append(
                f"{review_id}: got ({res['target_level']}, {res['rule_id']}) "
                f"expected ({exp_level}, {exp_rule}); "
                f"class_group={res['class_group']} scene_tier={res['scene_tier']} "
                f"missing={res['missing_fields']}"
            )

        out_rows.append({
            "review_id": review_id,
            "bag_id": rec.get("bag_id", ""),
            "proposal_class_name": rec.get("proposal_class_name", ""),
            "reviewer_label": rec.get("reviewer_label", ""),
            "expected_target_level": exp_level,
            "expected_rule": exp_rule,
            "generated_target_level": res["target_level"],
            "generated_target_value": f"{res['target_value']:.4f}",
            "generated_rule": res["rule_id"],
            "generated_rules_fired": "|".join(res["rules_fired"]),
            "class_group": res["class_group"],
            "scene_tier": res["scene_tier"],
            "match": "true" if ok else "false",
            "missing_fields": "|".join(res["missing_fields"]) if res["missing_fields"] else "",
        })

    if verbose or n_mismatch:
        for m in mismatches:
            print(m)

    print()
    print(f"== v3 generator check on {len(out_rows)} reviewed rows ==")
    print(f"  matched : {n_match}")
    print(f"  mismatch: {n_mismatch}")

    if out_csv:
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        with open(out_csv, "w", encoding="utf-8", newline="") as fh:
            if out_rows:
                w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
                w.writeheader()
                w.writerows(out_rows)
        print(f"  wrote   : {out_csv}")

    return 0 if n_mismatch == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--spec",
        default=os.path.join(_ROOT, "configs", "label_spec_reliability_v3.yaml"),
    )
    ap.add_argument(
        "--crosswalk_csv",
        default=os.path.join(
            _ROOT,
            "test", "run_characterize_sixbag_active_20260419",
            "v2_human_cross_modal_crosswalk", "tables",
            "reviewed_event_crosswalk.csv",
        ),
    )
    ap.add_argument(
        "--out_csv",
        default=os.path.join(
            _ROOT,
            "test", "run_characterize_sixbag_active_20260419",
            "v3_generator_support_review", "tables",
            "v3_reviewed_crosswalk_generator_check.csv",
        ),
    )
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    return run(args.spec, args.crosswalk_csv, args.out_csv, args.verbose)


if __name__ == "__main__":
    sys.exit(main())
