#!/usr/bin/env python3
"""v3 proxy-label distribution and training-readiness review.

Read-only analysis script. Does NOT train, calibrate, change any config,
or overwrite any label file. Produces CSV tables + a summary JSON + a
human findings markdown under data/labels/v3_distribution_review/.

Inputs:
  - data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1.jsonl
  - data/labels/reliability_proxy_v2_dino_mask2former.jsonl
  - data/paired/dino_mask2former/v3_label_inputs/proposal_paired_manifest_v3_enriched.jsonl
  - test/run_characterize_sixbag_active_20260419/
      manual_regime_review_packet/sheets/regime_review_label_sheet.csv
      v2_human_cross_modal_crosswalk/tables/reviewed_event_crosswalk.csv
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, List, Optional, Tuple

_THIS = Path(__file__).resolve()
_ROOT = _THIS.parent.parent

V3_PATH = _ROOT / "data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1.jsonl"
V2_PATH = _ROOT / "data/labels/reliability_proxy_v2_dino_mask2former.jsonl"
ENRICHED_PATH = _ROOT / "data/paired/dino_mask2former/v3_label_inputs/proposal_paired_manifest_v3_enriched.jsonl"
CROSSWALK_PATH = _ROOT / "test/run_characterize_sixbag_active_20260419/v2_human_cross_modal_crosswalk/tables/reviewed_event_crosswalk.csv"
REVIEW_SHEET_PATH = _ROOT / "test/run_characterize_sixbag_active_20260419/manual_regime_review_packet/sheets/regime_review_label_sheet.csv"

OUT_DIR = _ROOT / "data/labels/v3_distribution_review"
TABLES_DIR = OUT_DIR / "tables"
PLOTS_DIR = OUT_DIR / "plots"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def _jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _csv_dict(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, cols: List[str], rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def _bin_num(val: Optional[float], edges: List[float], labels: List[str]) -> str:
    if val is None:
        return "null"
    try:
        v = float(val)
    except (TypeError, ValueError):
        return "null"
    for i, e in enumerate(edges):
        if v < e:
            return labels[i]
    return labels[-1]


def main() -> int:
    # ------------------------------------------------------------------
    # Load inputs
    # ------------------------------------------------------------------
    v3_rows = _jsonl(V3_PATH)
    v2_rows = _jsonl(V2_PATH)
    enriched_rows = _jsonl(ENRICHED_PATH)
    crosswalk = _csv_dict(CROSSWALK_PATH)

    def key(r: Dict[str, Any]) -> Tuple[str, str, int]:
        return (r["bag_id"], r["frame_id"], int(r["proposal_index"]))

    v3_by_key = {key(r): r for r in v3_rows}
    v2_by_key = {key(r): r for r in v2_rows}
    enriched_by_key = {(r["bag_id"], r["frame_id"], int(r["proposal_index"])): r
                       for r in enriched_rows}

    assert len(v3_rows) == len(v2_rows) == len(enriched_rows) == 4456, (
        len(v3_rows), len(v2_rows), len(enriched_rows))

    # ------------------------------------------------------------------
    # A. Basic v3 distribution
    # ------------------------------------------------------------------
    target_level_c: Counter = Counter()
    target_value_c: Counter = Counter()
    rule_c: Counter = Counter()
    class_group_c: Counter = Counter()
    scene_tier_c: Counter = Counter()
    bag_c: Counter = Counter()
    sample_weight_c: Counter = Counter()
    missing_flag = 0
    for r in v3_rows:
        target_level_c[r["target_level"]] += 1
        target_value_c[round(r["target_value"], 4)] += 1
        p = r["provenance"]
        rule_c[p["rule_id"]] += 1
        class_group_c[p["class_group"]] += 1
        scene_tier_c[p["scene_tier"]] += 1
        bag_c[r["bag_id"]] += 1
        sample_weight_c[round(r["sample_weight"], 4)] += 1
        if p.get("missing_fields_used_or_skipped"):
            missing_flag += 1

    _write_csv(TABLES_DIR / "v3_distribution_by_target_level.csv",
               ["target_level", "target_value", "n", "share"],
               [{"target_level": k,
                 "target_value": {"useful_clear": 1.0, "useful_degraded": 0.7,
                                  "ambiguous": 0.4, "not_useful": 0.0}[k],
                 "n": v, "share": round(v / len(v3_rows), 4)}
                for k, v in sorted(target_level_c.items(),
                                   key=lambda kv: -kv[1])])

    _write_csv(TABLES_DIR / "v3_distribution_by_rule.csv",
               ["rule_id", "n", "share"],
               [{"rule_id": k, "n": v, "share": round(v / len(v3_rows), 4)}
                for k, v in sorted(rule_c.items(), key=lambda kv: -kv[1])])

    _write_csv(TABLES_DIR / "v3_distribution_by_class_group.csv",
               ["class_group", "n", "share"],
               [{"class_group": k, "n": v, "share": round(v / len(v3_rows), 4)}
                for k, v in sorted(class_group_c.items(),
                                   key=lambda kv: -kv[1])])

    # per-class-group × target-level cross-tab
    cg_level: Dict[Tuple[str, str], int] = Counter()
    for r in v3_rows:
        cg_level[(r["provenance"]["class_group"], r["target_level"])] += 1

    _write_csv(TABLES_DIR / "v3_distribution_by_bag.csv",
               ["bag_id", "n", "useful_clear", "useful_degraded", "ambiguous", "not_useful"],
               [{"bag_id": b,
                 "n": bag_c[b],
                 "useful_clear": sum(1 for r in v3_rows if r["bag_id"] == b
                                     and r["target_level"] == "useful_clear"),
                 "useful_degraded": sum(1 for r in v3_rows if r["bag_id"] == b
                                        and r["target_level"] == "useful_degraded"),
                 "ambiguous": sum(1 for r in v3_rows if r["bag_id"] == b
                                  and r["target_level"] == "ambiguous"),
                 "not_useful": sum(1 for r in v3_rows if r["bag_id"] == b
                                   and r["target_level"] == "not_useful")}
                for b in sorted(bag_c)])

    # ------------------------------------------------------------------
    # B. Manual review cross-check
    # ------------------------------------------------------------------
    mr_rows: List[Dict[str, Any]] = []
    mr_match = 0
    mr_miss = 0
    mr_usefulclasses_to_not_useful: List[Dict[str, Any]] = []
    hu_level_hist: Counter = Counter()
    hu_v2_hist: Counter = Counter()
    for e in crosswalk:
        kb = e.get("bag_id", "")
        kf = e.get("frame_id_manifest", "")
        kp_raw = e.get("proposal_index", "")
        try:
            kp = int(kp_raw)
        except (TypeError, ValueError):
            kp = -1
        v3_rec = v3_by_key.get((kb, kf, kp))
        v2_rec = v2_by_key.get((kb, kf, kp))
        if v3_rec is None:
            mr_miss += 1
        else:
            mr_match += 1
        human = (e.get("reviewer_label") or "").strip()
        v3_target = v3_rec["target_level"] if v3_rec else None
        v3_value = v3_rec["target_value"] if v3_rec else None
        v3_rule = v3_rec["provenance"]["rule_id"] if v3_rec else None
        v2_y = v2_rec["y_reliable"] if v2_rec else None
        prob_rel = e.get("prob_reliable", "")
        # expectation
        if human == "reliable_useful":
            expected = {"useful_clear", "useful_degraded"}
            agree = v3_target in expected
        elif human == "ambiguous":
            expected = {"useful_degraded", "ambiguous"}
            agree = v3_target in expected
        else:
            expected = set()
            agree = None
        mr_rows.append({
            "review_id": e.get("review_id"),
            "bag_id": kb,
            "frame_id_manifest": kf,
            "proposal_index": kp,
            "proposal_class_name": e.get("proposal_class_name"),
            "prob_reliable": prob_rel,
            "runtime_reliable": e.get("reliable"),
            "reviewer_label": human,
            "reviewer_notes": e.get("reviewer_notes"),
            "v2_y_reliable": v2_y,
            "v2_rules_fired": ";".join(v2_rec["provenance"]["rules_fired"]) if v2_rec else "",
            "v3_target_level": v3_target,
            "v3_target_value": v3_value,
            "v3_rule_id": v3_rule,
            "v3_agrees_with_human_expectation": agree,
            "expected_v3_levels": "|".join(sorted(expected)) if expected else "",
        })
        if human == "reliable_useful":
            hu_level_hist[v3_target or "missing"] += 1
            hu_v2_hist[1 if v2_y == 1 else 0] += 1
            if v3_target == "not_useful":
                mr_usefulclasses_to_not_useful.append({
                    "review_id": e.get("review_id"),
                    "bag_id": kb, "frame_id_manifest": kf,
                    "proposal_index": kp,
                    "proposal_class_name": e.get("proposal_class_name"),
                    "v3_rule_id": v3_rule,
                    "v2_y_reliable": v2_y,
                })

    _write_csv(TABLES_DIR / "manual_review_vs_v3.csv",
               ["review_id", "bag_id", "frame_id_manifest", "proposal_index",
                "proposal_class_name", "prob_reliable", "runtime_reliable",
                "reviewer_label", "reviewer_notes",
                "v2_y_reliable", "v2_rules_fired",
                "v3_target_level", "v3_target_value", "v3_rule_id",
                "v3_agrees_with_human_expectation", "expected_v3_levels"],
               mr_rows)

    # ------------------------------------------------------------------
    # C. v2 vs v3 shift (keys match 1:1 since both 4456)
    # ------------------------------------------------------------------
    shift_ct: Dict[Tuple[int, str], int] = Counter()
    for k, v3r in v3_by_key.items():
        v2r = v2_by_key.get(k)
        if v2r is None:
            continue
        shift_ct[(int(v2r["y_reliable"]), v3r["target_level"])] += 1
    shift_rows = [{"v2_y_reliable": y,
                   "v3_target_level": tl,
                   "n": n,
                   "share_of_all": round(n / len(v3_rows), 4)}
                  for (y, tl), n in sorted(shift_ct.items(),
                                           key=lambda kv: (-kv[1]))]
    _write_csv(TABLES_DIR / "v3_vs_v2_label_shift.csv",
               ["v2_y_reliable", "v3_target_level", "n", "share_of_all"],
               shift_rows)

    # Derived counts
    v2pos_v3notuseful = shift_ct.get((1, "not_useful"), 0)
    v2pos_v3ambig = shift_ct.get((1, "ambiguous"), 0)
    v2pos_v3useful = shift_ct.get((1, "useful_clear"), 0) + shift_ct.get((1, "useful_degraded"), 0)
    v2neg_v3useful = shift_ct.get((0, "useful_clear"), 0) + shift_ct.get((0, "useful_degraded"), 0)
    v2neg_v3ambig = shift_ct.get((0, "ambiguous"), 0)
    v2neg_v3notuseful = shift_ct.get((0, "not_useful"), 0)

    # ------------------------------------------------------------------
    # D. R2 hard-negative audit
    # ------------------------------------------------------------------
    r2_rows = [r for r in v3_rows if r["provenance"]["rule_id"] == "R2_hard_not_useful_no_support"]
    r2_cg_c: Counter = Counter()
    r2_class_c: Counter = Counter()
    r2_suspicious: List[Dict[str, Any]] = []

    score_edges = [0.15, 0.25, 0.40, 0.60, 0.80]
    score_labels = ["<0.15", "0.15-0.25", "0.25-0.40", "0.40-0.60", "0.60-0.80", ">=0.80"]
    iou_edges = [0.001, 0.008, 0.03, 0.1]
    iou_labels = ["<0.001", "0.001-0.008", "0.008-0.03", "0.03-0.10", ">=0.10"]
    wf_edges = [0.02, 0.10, 0.30]
    wf_labels = ["<0.02", "0.02-0.10", "0.10-0.30", ">=0.30"]
    fwf_edges = [0.10, 0.20, 0.35, 0.50]
    fwf_labels = ["<0.10", "0.10-0.20", "0.20-0.35", "0.35-0.50", ">=0.50"]

    r2_score_hist: Counter = Counter()
    r2_iou_hist: Counter = Counter()
    r2_wf_hist: Counter = Counter()
    r2_fwf_hist: Counter = Counter()

    for r in r2_rows:
        sig = r["provenance"]["signals"]
        cg = r["provenance"]["class_group"]
        cn = r.get("proposal_class_name", "") or ""
        r2_cg_c[cg] += 1
        r2_class_c[cn] += 1
        r2_score_hist[_bin_num(sig.get("score"), score_edges, score_labels)] += 1
        r2_iou_hist[_bin_num(sig.get("iou_water_mask_box"), iou_edges, iou_labels)] += 1
        r2_wf_hist[_bin_num(sig.get("water_frac_inside_box"), wf_edges, wf_labels)] += 1
        r2_fwf_hist[_bin_num(sig.get("frame_water_area_frac"), fwf_edges, fwf_labels)] += 1
        # Suspicious if:
        #   - class_group is NOT generic_other (R2 only applies to generic_other
        #     by spec; a non-generic_other landing here would be a BUG)
        #   - OR high detector score + R2
        #   - OR high frame_water_area_frac + R2 (scene clearly waterway but class
        #     is generic_other with no box support)
        suspicious_reasons: List[str] = []
        if cg != "generic_other":
            suspicious_reasons.append("non_generic_other_in_R2")
        try:
            if float(sig.get("score") or 0) >= 0.50:
                suspicious_reasons.append(f"high_score_{sig.get('score'):.2f}")
        except Exception:
            pass
        try:
            if float(sig.get("frame_water_area_frac") or 0) >= 0.50:
                suspicious_reasons.append(
                    f"high_frame_water_{sig.get('frame_water_area_frac'):.2f}")
        except Exception:
            pass
        if suspicious_reasons:
            r2_suspicious.append({
                "bag_id": r["bag_id"], "frame_id": r["frame_id"],
                "proposal_index": r["proposal_index"],
                "class_name": cn, "class_group": cg,
                "score": sig.get("score"),
                "iou_water_mask_box": sig.get("iou_water_mask_box"),
                "water_frac_inside_box": sig.get("water_frac_inside_box"),
                "frame_water_area_frac": sig.get("frame_water_area_frac"),
                "box_area_frac_of_frame": sig.get("box_area_frac_of_frame"),
                "reasons": "|".join(suspicious_reasons),
            })

    _write_csv(TABLES_DIR / "r2_hard_negative_audit.csv",
               ["bag_id", "frame_id", "proposal_index", "class_name", "class_group",
                "score", "iou_water_mask_box", "water_frac_inside_box",
                "frame_water_area_frac", "box_area_frac_of_frame", "reasons"],
               r2_suspicious)

    # ------------------------------------------------------------------
    # E. Ambiguous (R12) audit
    # ------------------------------------------------------------------
    r12_rows = [r for r in v3_rows if r["provenance"]["rule_id"] == "R12_default_ambiguous"]
    r12_cg_c: Counter = Counter()
    r12_class_c: Counter = Counter()
    r12_bag_c: Counter = Counter()
    r12_score_hist: Counter = Counter()
    r12_suspicious: List[Dict[str, Any]] = []
    for r in r12_rows:
        sig = r["provenance"]["signals"]
        cg = r["provenance"]["class_group"]
        cn = r.get("proposal_class_name", "") or ""
        r12_cg_c[cg] += 1
        r12_class_c[cn] += 1
        r12_bag_c[r["bag_id"]] += 1
        r12_score_hist[_bin_num(sig.get("score"), score_edges, score_labels)] += 1
        # attach enriched cross-modal context
        enr = enriched_by_key.get((r["bag_id"], r["frame_id"], r["proposal_index"]))
        cons = enr.get("cross_modal_consistency_score") if enr else None
        agree_bucket = enr.get("agreement_bucket") if enr else ""
        reasons: List[str] = []
        if cg not in ("generic_other",) and cg in (
                "watercraft", "structure_over_water", "thin_structure",
                "shoreline_context", "human_or_dock_context"):
            reasons.append(f"useful_class_group:{cg}")
        try:
            if float(sig.get("score") or 0) >= 0.50 and (cons is None or float(cons) >= 0.6):
                reasons.append(f"high_score_and_consistency_score={sig.get('score'):.2f}_cons={cons}")
        except Exception:
            pass
        if reasons:
            r12_suspicious.append({
                "bag_id": r["bag_id"], "frame_id": r["frame_id"],
                "proposal_index": r["proposal_index"],
                "class_name": cn, "class_group": cg,
                "score": sig.get("score"),
                "iou_water_mask_box": sig.get("iou_water_mask_box"),
                "water_frac_inside_box": sig.get("water_frac_inside_box"),
                "frame_water_area_frac": sig.get("frame_water_area_frac"),
                "box_area_frac_of_frame": sig.get("box_area_frac_of_frame"),
                "cross_modal_consistency_score": cons,
                "agreement_bucket": agree_bucket,
                "reasons": "|".join(reasons),
            })

    _write_csv(TABLES_DIR / "ambiguous_fallback_audit.csv",
               ["bag_id", "frame_id", "proposal_index", "class_name", "class_group",
                "score", "iou_water_mask_box", "water_frac_inside_box",
                "frame_water_area_frac", "box_area_frac_of_frame",
                "cross_modal_consistency_score", "agreement_bucket", "reasons"],
               r12_suspicious)

    # ------------------------------------------------------------------
    # F. Training-readiness checks
    # ------------------------------------------------------------------
    tr_checks: List[Dict[str, Any]] = []

    def check(name: str, pass_: bool, detail: str) -> None:
        tr_checks.append({
            "check": name,
            "pass": "yes" if pass_ else "no",
            "detail": detail,
        })

    check("row_count_matches_enriched_manifest",
          len(v3_rows) == 4456,
          f"v3_rows={len(v3_rows)}, expected=4456")
    check("keys_unique_and_match_v2_keys",
          len(v3_by_key) == len(v3_rows) and set(v3_by_key) == set(v2_by_key),
          f"v3_unique_keys={len(v3_by_key)}, v2_unique_keys={len(v2_by_key)}, "
          f"intersection={len(set(v3_by_key) & set(v2_by_key))}")
    check("no_missing_required_fields",
          missing_flag == 0,
          f"rows_with_missing_field_tokens={missing_flag}")
    check("no_UNMATCHED_FALLBACK",
          rule_c.get("UNMATCHED_FALLBACK", 0) == 0,
          f"unmatched={rule_c.get('UNMATCHED_FALLBACK', 0)}")
    check("R2_only_generic_other",
          all(r["provenance"]["class_group"] == "generic_other" for r in r2_rows),
          f"R2_rows={len(r2_rows)}, non_generic={sum(1 for r in r2_rows if r['provenance']['class_group'] != 'generic_other')}")
    check("thin_structure_never_not_useful",
          not any(r["provenance"]["class_group"] == "thin_structure"
                  and r["target_level"] == "not_useful" for r in v3_rows),
          f"thin_structure_not_useful_count="
          f"{sum(1 for r in v3_rows if r['provenance']['class_group']=='thin_structure' and r['target_level']=='not_useful')}")
    check("human_reliable_useful_rows_not_mapped_to_not_useful",
          len(mr_usefulclasses_to_not_useful) == 0,
          f"n_human_reliable_useful_to_v3_not_useful={len(mr_usefulclasses_to_not_useful)}")
    hu_useful_v3useful = hu_level_hist.get("useful_clear", 0) + hu_level_hist.get("useful_degraded", 0)
    check("majority_of_human_reliable_useful_in_useful_bucket",
          hu_useful_v3useful >= 18,
          f"human_reliable_useful_hist={dict(hu_level_hist)} "
          f"(useful_clear+useful_degraded={hu_useful_v3useful}/23)")
    # v3 upshift direction vs v2 on reviewed rows
    hu_v2pos = hu_v2_hist.get(1, 0)
    hu_v2neg = hu_v2_hist.get(0, 0)
    check("v3_recovers_v2_suppressed_human_useful_rows",
          hu_useful_v3useful > hu_v2pos,
          f"of 23 human-reliable_useful rows, v2_positive={hu_v2pos}, "
          f"v3_useful(clear+degraded)={hu_useful_v3useful}")
    check("no_suspicious_R2_rows_with_non_generic_class_group",
          not any("non_generic_other_in_R2" in row["reasons"] for row in r2_suspicious),
          f"non_generic_in_R2={sum(1 for row in r2_suspicious if 'non_generic_other_in_R2' in row['reasons'])}")
    check("ambiguous_share_in_reasonable_range",
          0.15 <= (target_level_c["ambiguous"] / len(v3_rows)) <= 0.40,
          f"ambiguous_share={target_level_c['ambiguous']/len(v3_rows):.4f}")

    _write_csv(TABLES_DIR / "training_readiness_checks.csv",
               ["check", "pass", "detail"], tr_checks)

    any_fail = any(c["pass"] == "no" for c in tr_checks)

    # ------------------------------------------------------------------
    # Summary JSON
    # ------------------------------------------------------------------
    summary: Dict[str, Any] = {
        "schema_version": "v3_distribution_review_summary_v1",
        "inputs": {
            "v3_path": str(V3_PATH.relative_to(_ROOT)),
            "v2_path": str(V2_PATH.relative_to(_ROOT)),
            "enriched_manifest_path": str(ENRICHED_PATH.relative_to(_ROOT)),
            "crosswalk_path": str(CROSSWALK_PATH.relative_to(_ROOT)),
            "review_sheet_path": str(REVIEW_SHEET_PATH.relative_to(_ROOT)),
        },
        "row_count": len(v3_rows),
        "distribution": {
            "target_level_hist": dict(target_level_c),
            "target_value_hist": {str(k): v for k, v in sorted(target_value_c.items())},
            "rule_hist": dict(rule_c),
            "class_group_hist": dict(class_group_c),
            "scene_tier_hist": dict(scene_tier_c),
            "bag_hist": dict(bag_c),
            "sample_weight_hist": {str(k): v for k, v in sorted(sample_weight_c.items())},
            "class_group_x_target_level": {
                f"{cg}|{lvl}": n for (cg, lvl), n in sorted(cg_level.items())
            },
            "rows_with_missing_field_tokens": missing_flag,
        },
        "manual_review_cross_check": {
            "reviewed_events": len(crosswalk),
            "matched_in_v3": mr_match,
            "unmatched_in_v3": mr_miss,
            "reviewer_label_hist": dict(Counter(r.get("reviewer_label", "") for r in crosswalk)),
            "human_reliable_useful_v3_target_level_hist": dict(hu_level_hist),
            "human_reliable_useful_v2_y_reliable_hist": {str(k): v for k, v in hu_v2_hist.items()},
            "human_reliable_useful_mapped_to_v3_not_useful": mr_usefulclasses_to_not_useful,
        },
        "v2_v3_shift": {
            "shift_counts": {f"v2={y},v3={tl}": n for (y, tl), n in shift_ct.items()},
            "v2_positive_to_v3_useful": v2pos_v3useful,
            "v2_positive_to_v3_ambiguous": v2pos_v3ambig,
            "v2_positive_to_v3_not_useful": v2pos_v3notuseful,
            "v2_negative_to_v3_useful": v2neg_v3useful,
            "v2_negative_to_v3_ambiguous": v2neg_v3ambig,
            "v2_negative_to_v3_not_useful": v2neg_v3notuseful,
        },
        "r2_audit": {
            "n_r2_rows": len(r2_rows),
            "r2_class_group_hist": dict(r2_cg_c),
            "r2_class_name_top15": dict(r2_class_c.most_common(15)),
            "r2_score_hist": dict(r2_score_hist),
            "r2_iou_hist": dict(r2_iou_hist),
            "r2_water_frac_hist": dict(r2_wf_hist),
            "r2_frame_water_frac_hist": dict(r2_fwf_hist),
            "r2_suspicious_row_count": len(r2_suspicious),
            "r2_suspicious_reasons_hist": dict(Counter(
                reason for row in r2_suspicious for reason in row["reasons"].split("|")
            )),
        },
        "r12_audit": {
            "n_r12_rows": len(r12_rows),
            "r12_class_group_hist": dict(r12_cg_c),
            "r12_class_name_top15": dict(r12_class_c.most_common(15)),
            "r12_bag_hist": dict(r12_bag_c),
            "r12_score_hist": dict(r12_score_hist),
            "r12_suspicious_row_count": len(r12_suspicious),
            "r12_suspicious_reasons_hist": dict(Counter(
                reason for row in r12_suspicious for reason in row["reasons"].split("|")
            )),
        },
        "training_readiness": {
            "checks": tr_checks,
            "any_check_failed": any_fail,
        },
        "caveats": [
            "v3 labels are proxy labels, not human ground truth.",
            "v3 is INACTIVE. v2.0 remains canonical.",
            "No v3 model exists; no threshold/calibration change.",
            "Runtime τ remains the packaged v2 threshold ≈ 0.8823, frozen until a v3 model and its own calibration exist.",
            "Enriched manifest cross-modal fields are heuristic, not full Bayesian uncertainty.",
            "The user has a premade real-world / image-level perturbation script for robustness testing AFTER v3 model + calibration; it is NOT superseded by the prior synthetic rule-system audit and must NOT be run in this review step.",
        ],
    }
    with open(OUT_DIR / "v3_distribution_review_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ------------------------------------------------------------------
    # Plots (matplotlib if available)
    # ------------------------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        plt = None

    if plt is not None:
        labels = ["useful_clear", "useful_degraded", "ambiguous", "not_useful"]
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.bar(labels, [target_level_c[x] for x in labels], color="#3b6ba5")
        ax.set_ylabel("n rows")
        ax.set_title("v3 target-level distribution (n=4456)")
        for i, x in enumerate(labels):
            ax.text(i, target_level_c[x] + 30, str(target_level_c[x]),
                    ha="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "v3_target_distribution.png", dpi=120)
        plt.close(fig)

        # v2 vs v3 shift (stacked)
        fig, ax = plt.subplots(figsize=(8, 3.8))
        y_vals = [0, 1]
        bottoms = [0.0, 0.0]
        colors = {"useful_clear": "#2a8c3e", "useful_degraded": "#7fc08a",
                 "ambiguous": "#d4b100", "not_useful": "#c44343"}
        for lvl in labels:
            vals = [shift_ct.get((y, lvl), 0) for y in y_vals]
            ax.bar(["v2_negative", "v2_positive"], vals, bottom=bottoms,
                   color=colors[lvl], label=lvl)
            bottoms = [bottoms[i] + vals[i] for i in range(2)]
        ax.set_ylabel("n rows")
        ax.set_title("v2 y_reliable → v3 target_level shift (n=4456)")
        ax.legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "v3_vs_v2_shift.png", dpi=120)
        plt.close(fig)

        # Rule distribution (top 10)
        top_rules = sorted(rule_c.items(), key=lambda kv: -kv[1])[:12]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.barh([k for k, _ in top_rules][::-1],
                [v for _, v in top_rules][::-1], color="#4a5d7e")
        ax.set_xlabel("n rows")
        ax.set_title("v3 rule distribution (top 12)")
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "v3_rule_distribution.png", dpi=120)
        plt.close(fig)

        # Class group × target level
        groups = ["structure_over_water", "watercraft", "thin_structure",
                  "shoreline_context", "human_or_dock_context", "generic_other"]
        fig, ax = plt.subplots(figsize=(10, 4.2))
        bottoms = np.zeros(len(groups))
        for lvl in labels:
            vals = np.array([cg_level.get((g, lvl), 0) for g in groups])
            ax.bar(groups, vals, bottom=bottoms, label=lvl, color=colors[lvl])
            bottoms += vals
        ax.set_ylabel("n rows")
        ax.set_title("v3 target_level distribution by class_group")
        ax.legend(fontsize=8)
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
        fig.tight_layout()
        fig.savefig(PLOTS_DIR / "v3_target_by_class_group.png", dpi=120)
        plt.close(fig)

    # return counts for the caller to print
    print(json.dumps({
        "row_count": len(v3_rows),
        "target_level_hist": dict(target_level_c),
        "r2_n": len(r2_rows),
        "r2_suspicious_n": len(r2_suspicious),
        "r12_n": len(r12_rows),
        "r12_suspicious_n": len(r12_suspicious),
        "mr_match": mr_match,
        "mr_miss": mr_miss,
        "human_reliable_useful_hist_v3": dict(hu_level_hist),
        "human_reliable_useful_v2_pos": hu_v2_hist.get(1, 0),
        "v2pos_v3useful": v2pos_v3useful,
        "v2pos_v3ambig": v2pos_v3ambig,
        "v2pos_v3notuseful": v2pos_v3notuseful,
        "v2neg_v3useful": v2neg_v3useful,
        "v2neg_v3ambig": v2neg_v3ambig,
        "v2neg_v3notuseful": v2neg_v3notuseful,
        "any_check_failed": any_fail,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
