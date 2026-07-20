#!/usr/bin/env python3
"""
Build v2 vs human vs cross-modal crosswalk for stratified manual review (25 events).

Join strategy:
1) Exact: (bag_id, proposal_index, score, iou, wf) rounded — matches training label JSONL rows.
2) Else nearest: among proposal_paired_manifest rows with same bag_id + proposal_index,
   minimize L2 distance in normalized (score, iou, water_frac) space (live vs offline differ).

Does not modify labels or configs.
"""
from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

TAU = 0.8823032379150391

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None


def normp(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p))


def round_key(score: float, iou: float, wf: float) -> Tuple[float, float, float]:
    return (round(score, 6), round(iou, 8), round(wf, 8))


def load_jsonl_labels(path: Path) -> Tuple[Dict[Tuple[Any, ...], Dict[str, Any]], List[Dict[str, Any]]]:
    exact: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    all_rows: List[Dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            all_rows.append(d)
            bag = d.get("bag_id")
            pi = int(d.get("proposal_index", -1))
            sig = (d.get("provenance") or {}).get("signals") or {}
            s = float(sig.get("score", 0.0))
            iou = float(sig.get("iou_water_mask_box", 0.0))
            wf = float(sig.get("water_frac_inside_box", 0.0))
            k = (bag, pi) + round_key(s, iou, wf)
            exact[k] = d
    return exact, all_rows


def load_manifest_by_bag_prop(mpath: Path) -> Dict[Tuple[str, int], List[Dict[str, Any]]]:
    out: Dict[Tuple[str, int], List[Dict[str, Any]]] = defaultdict(list)
    with mpath.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            bag = d.get("bag_id")
            pi = int(d.get("proposal_index", -1))
            out[(str(bag), pi)].append(d)
    return dict(out)


def nearest_manifest_row(
    bag_id: str, proposal_index: int, score: float, iou: float, wf: float, index: Dict[Tuple[str, int], List[Dict[str, Any]]]
) -> Tuple[Optional[Dict[str, Any]], float]:
    key = (bag_id, proposal_index)
    cands = index.get(key) or []
    if not cands:
        return None, float("inf")
    best = None
    best_d = float("inf")
    for m in cands:
        s0 = float(m.get("score", 0.0))
        i0 = float(m.get("iou_water_mask_box", 0.0))
        w0 = float(m.get("water_frac_inside_box", 0.0))
        # normalized distance — scales chosen so score dominates when iou/wf near zero
        d = math.sqrt(
            ((score - s0) / 0.15) ** 2 + ((iou - i0) / 0.02) ** 2 + ((wf - w0) / 0.1) ** 2
        )
        if d < best_d:
            best_d = d
            best = m
    return best, best_d


def v2_row_for_manifest(manifest_row: Dict[str, Any], exact: Dict[Tuple[Any, ...], Any], all_v2: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    bag = manifest_row.get("bag_id")
    pi = int(manifest_row.get("proposal_index", -1))
    s = float(manifest_row.get("score", 0.0))
    iou = float(manifest_row.get("iou_water_mask_box", 0.0))
    wf = float(manifest_row.get("water_frac_inside_box", 0.0))
    k = (bag, pi) + round_key(s, iou, wf)
    if k in exact:
        return exact[k]
    for d in all_v2:
        if (
            d.get("bag_id") == bag
            and int(d.get("proposal_index", -2)) == pi
            and d.get("frame_id") == manifest_row.get("frame_id")
        ):
            return d
    return None


def read_aligned_signals(aligned_path: str) -> Tuple[Optional[str], int, str, float, float, float]:
    with open(aligned_path, encoding="utf-8") as f:
        d = json.load(f)
    bbox = d.get("bbox") or {}
    aln = d.get("aligned") or {}
    frame_id = d.get("frame_id")
    pi = int(d.get("proposal_index", 0))
    cls = str(bbox.get("class_name") or "")
    score = float(bbox.get("score") or 0.0)
    iou = float(aln.get("iou_water_mask_box") or 0.0)
    wf = float(aln.get("water_frac_inside_box") or 0.0)
    return frame_id, pi, cls, score, iou, wf


def pressure_type(
    human_useful: bool,
    human_amb: bool,
    v2_pos: Optional[bool],
    packaged_pos: bool,
    cons: Optional[float],
    primary: str,
    bucket: str,
    rules: str,
    nearest_d: float,
) -> str:
    if v2_pos is None:
        return "insufficient_join_evidence"
    # Very loose live↔offline match — v2 label may not correspond to the same scene.
    if not math.isnan(nearest_d) and nearest_d > 1.0:
        return "insufficient_join_evidence"
    # Human useful, v2 negative, model low — head disagrees with both
    if human_useful and not v2_pos and not packaged_pos:
        if primary == "cross_modal_conflict" or "cross_modal_conflict" in primary:
            return "cross_modal_conflict_real"
        if bucket == "thin_structure_low_iou_expected" or "R5" in rules or "R7" in rules:
            return "class_semantics_gap"
        if cons is not None and cons >= 0.5:
            return "proxy_semantics_gap_mix"
        return "class_semantics_gap"
    if human_useful and v2_pos and not packaged_pos:
        return "model_calibration_or_feature_gap"
    if human_useful and not v2_pos and packaged_pos:
        return "proxy_vs_runtime_mismatch_nearest_join"
    if human_amb and not v2_pos:
        if "segmenter" in primary or "degraded" in primary:
            return "useful_degraded_needed"
        return "useful_degraded_needed"
    if not human_useful and not v2_pos and primary in ("segmenter_weak", "cross_modal_conflict"):
        return "detector_or_segmenter_quality_issue"
    return "review_case_by_case"


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    run_dir = root / "test/run_characterize_sixbag_active_20260419"
    out_dir = run_dir / "v2_human_cross_modal_crosswalk"
    tbl = out_dir / "tables"
    plots = out_dir / "plots"
    for d in (out_dir, tbl, plots):
        d.mkdir(parents=True, exist_ok=True)

    v2_path = root / "data/labels/reliability_proxy_v2_dino_mask2former.jsonl"
    manifest_path = root / "data/paired/dino_mask2former/proposal_paired_manifest.jsonl"
    packet = run_dir / "manual_regime_review_packet"
    cand_path = packet / "selected_events/review_candidates.json"
    sheet_path = packet / "sheets/regime_review_label_sheet.csv"
    audit_csv = run_dir / "cross_modal_audit/tables/event_level_cross_modal_audit.csv"

    exact, all_v2 = load_jsonl_labels(v2_path)
    manifest_index = load_manifest_by_bag_prop(manifest_path)

    audit_by_path: Dict[str, Dict[str, str]] = {}
    if audit_csv.is_file():
        with audit_csv.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                audit_by_path[normp(row["aligned_path"])] = row

    sheet_by_rid: Dict[str, Dict[str, str]] = {}
    if sheet_path.is_file():
        with sheet_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                sheet_by_rid[row["review_id"]] = row

    cands = json.loads(cand_path.read_text(encoding="utf-8"))["candidates"]

    rows_out: List[Dict[str, Any]] = []
    join_report: List[Dict[str, Any]] = []

    for c in cands:
        rid = c["review_id"]
        aligned_path = c["aligned_path"]
        bag_id = c["bag_id"]
        ap = normp(aligned_path)

        sh = sheet_by_rid.get(rid, {})
        reviewer_label = (sh.get("reviewer_label") or "").strip()
        reviewer_confidence = sh.get("reviewer_confidence", "")
        reviewer_notes = sh.get("reviewer_notes", "")

        prob = float(c.get("prob_reliable", 0.0))
        reliable = c.get("reliable")
        if isinstance(reliable, str):
            reliable = reliable.lower() in ("true", "1", "yes")
        reliable = bool(reliable)
        packaged_threshold = float(c.get("packaged_threshold", TAU))
        packaged_pos = reliable or prob >= packaged_threshold

        if stratum := c.get("stratum"):
            score_stratum = stratum
        else:
            score_stratum = "unknown"

        frame_id = ""
        proposal_index = -1
        proposal_class = c.get("proposal_class_name", "")
        dino = float(c.get("dino_score", 0.0))
        iou = 0.0
        wf = 0.0

        matched_v2 = False
        matched_manifest = False
        join_method = ""
        missing_reason = ""
        v2_row: Optional[Dict[str, Any]] = None
        man_row: Optional[Dict[str, Any]] = None
        nearest_d = float("nan")

        if not os.path.isfile(aligned_path):
            missing_reason = "aligned_file_missing"
            join_method = "none"
        else:
            try:
                frame_id, proposal_index, proposal_class, dino, iou, wf = read_aligned_signals(aligned_path)
            except (OSError, json.JSONDecodeError) as e:
                missing_reason = f"aligned_read_error:{e}"
                join_method = "none"
            else:
                k = (bag_id, proposal_index) + round_key(dino, iou, wf)
                if k in exact:
                    v2_row = exact[k]
                    matched_v2 = True
                    matched_manifest = True
                    join_method = "exact_signal_match"
                else:
                    man_row, nearest_d = nearest_manifest_row(bag_id, proposal_index, dino, iou, wf, manifest_index)
                    if man_row is not None and nearest_d < 2.5:
                        matched_manifest = True
                        v2_row = v2_row_for_manifest(man_row, exact, all_v2)
                        if v2_row is not None:
                            matched_v2 = True
                            join_method = f"nearest_manifest_nearest_d={nearest_d:.4f}"
                        else:
                            join_method = f"manifest_without_v2_row_d={nearest_d:.4f}"
                            missing_reason = "manifest_row_found_v2_missing"
                    else:
                        join_method = "no_match_within_threshold"
                        missing_reason = f"nearest_d={nearest_d:.4f}_or_no_manifest_rows"

        aud = audit_by_path.get(ap, {})

        prov = (v2_row or {}).get("provenance") or {}
        sig = prov.get("signals") or {}
        rules = prov.get("rules_fired") or []

        y_rel = v2_row.get("y_reliable") if v2_row else None
        s_wt = v2_row.get("sample_weight") if v2_row else None
        schema_v = v2_row.get("schema_version") if v2_row else ""
        spec_v = v2_row.get("reliability_label_spec_version") if v2_row else ""

        human_bin = reviewer_label == "reliable_useful"
        v2_bin = bool(y_rel == 1) if y_rel is not None else None
        human_useful_v2_neg = human_bin and v2_bin is False
        human_useful_pkg_neg = human_bin and not packaged_pos
        cons_f = float(aud.get("cross_modal_consistency_score") or 0) if aud else None
        agr = aud.get("agreement_bucket", "")
        prim = aud.get("primary_diagnostic_category", "")
        human_consistent_v2_neg = (
            human_bin
            and v2_bin is False
            and cons_f is not None
            and cons_f >= 0.45
            and agr in ("expected_geometry", "plausible_degraded")
        )

        likely = pressure_type(
            human_bin,
            reviewer_label == "ambiguous",
            v2_bin,
            packaged_pos,
            cons_f,
            prim,
            aud.get("class_overlap_bucket") or "",
            "|".join(rules) if isinstance(rules, list) else str(rules),
            nearest_d,
        )

        row_flat: Dict[str, Any] = {
            "review_id": rid,
            "bag_id": bag_id,
            "frame_id_live": frame_id,
            "frame_id_manifest": man_row.get("frame_id") if man_row else (v2_row or {}).get("frame_id", ""),
            "proposal_index": proposal_index,
            "aligned_path": aligned_path,
            "proposal_class_name": proposal_class,
            "prob_reliable": prob,
            "reliable": reliable,
            "packaged_threshold": packaged_threshold,
            "score_stratum": score_stratum,
            "reviewer_label": reviewer_label,
            "reviewer_confidence": reviewer_confidence,
            "reviewer_notes": reviewer_notes,
            "y_reliable": "" if y_rel is None else y_rel,
            "sample_weight": "" if s_wt is None else s_wt,
            "label_schema_version": schema_v,
            "reliability_label_spec_version": spec_v,
            "rules_fired": "|".join(rules) if isinstance(rules, list) else "",
            "v2_signal_score": sig.get("score", ""),
            "v2_signal_iou": sig.get("iou_water_mask_box", ""),
            "v2_signal_wf": sig.get("water_frac_inside_box", ""),
            "bag_tier": prov.get("bag_tier", ""),
            "manifest_aligned_record_path": man_row.get("aligned_record_path", "") if man_row else "",
            "nearest_manifest_distance": "" if math.isnan(nearest_d) else f"{nearest_d:.6f}",
            "join_method": join_method,
            "detector_score": aud.get("detector_score", ""),
            "n_raw": aud.get("n_raw", ""),
            "n_kept": aud.get("n_kept", ""),
            "n_suppressed": aud.get("n_suppressed", ""),
            "suppression_ratio": aud.get("suppression_ratio", ""),
            "box_area_frac_of_frame": aud.get("box_area_frac_of_frame", ""),
            "frame_water_area_frac": aud.get("frame_water_area_frac", ""),
            "water_frac_inside_box": aud.get("water_frac_inside_box", ""),
            "iou_water_mask_box": aud.get("iou_water_mask_box", ""),
            "class_overlap_bucket": aud.get("class_overlap_bucket", ""),
            "agreement_bucket": aud.get("agreement_bucket", ""),
            "cross_modal_consistency_score": aud.get("cross_modal_consistency_score", ""),
            "cross_modal_uncertainty_score": aud.get("cross_modal_uncertainty_score", ""),
            "event_instability_score": aud.get("event_instability_score", ""),
            "primary_diagnostic_category": aud.get("primary_diagnostic_category", ""),
            "diagnostic_flags": aud.get("diagnostic_flags", ""),
            "human_vs_model_case": aud.get("human_vs_model_case", ""),
            "human_binary_useful": human_bin,
            "v2_binary_positive": "" if v2_bin is None else v2_bin,
            "packaged_runtime_positive": packaged_pos,
            "human_useful_but_v2_negative": human_useful_v2_neg,
            "human_useful_but_packaged_negative": human_useful_pkg_neg,
            "human_useful_and_cross_modal_consistent_but_v2_negative": human_consistent_v2_neg,
            "likely_v3_pressure_type": likely,
        }
        rows_out.append(row_flat)

        join_report.append(
            {
                "review_id": rid,
                "aligned_path": aligned_path,
                "matched_v2_label": matched_v2,
                "matched_manifest": matched_manifest,
                "join_method": join_method,
                "nearest_manifest_distance": "" if math.isnan(nearest_d) else f"{nearest_d:.6f}",
                "missing_reason": missing_reason,
            }
        )

    # --- write reviewed_event_crosswalk.csv
    fieldnames = list(rows_out[0].keys()) if rows_out else []
    with (tbl / "reviewed_event_crosswalk.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)

    with (tbl / "join_quality_report.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(join_report[0].keys()) if join_report else [])
        w.writeheader()
        for r in join_report:
            w.writerow(r)

    def subdf(keyfn, name: str) -> None:
        agg: Dict[str, Counter] = defaultdict(Counter)
        for r in rows_out:
            k = keyfn(r)
            lbl = r.get("reviewer_label", "")
            yv = r.get("y_reliable")
            yvs = str(yv)
            agg[k]["n"] += 1
            agg[k][f"label_{lbl}"] += 1
            agg[k][f"v2_pos_{yv}"] += 1
        with (tbl / name).open("w", encoding="utf-8", newline="") as f:
            wo = csv.writer(f)
            keys = sorted(agg.keys())
            hdr = ["key", "n"] + sorted({x for k in agg for x in agg[k] if x != "n"})
            wo.writerow(hdr)
            for k in keys:
                row = [k, agg[k]["n"]]
                for h in hdr[2:]:
                    row.append(agg[k].get(h, 0))
                wo.writerow(row)

    # v2_vs_human_by_label
    by_lbl: Dict[str, Counter] = defaultdict(Counter)
    for r in rows_out:
        lb = r.get("reviewer_label") or "unknown"
        by_lbl[lb]["n"] += 1
        yr = r.get("y_reliable")
        if yr == "" or yr is None:
            by_lbl[lb]["v2_missing"] += 1
        else:
            by_lbl[lb][f"y_reliable_{yr}"] += 1
    with (tbl / "v2_vs_human_by_label.csv").open("w", encoding="utf-8", newline="") as f:
        wo = csv.writer(f)
        wo.writerow(["reviewer_label", "n", "y_reliable_0", "y_reliable_1", "v2_missing"])
        for lb in sorted(by_lbl.keys()):
            c = by_lbl[lb]
            wo.writerow([lb, c["n"], c.get("y_reliable_0", 0), c.get("y_reliable_1", 0), c.get("v2_missing", 0)])

    # v2_vs_human_by_class
    by_cls: Dict[str, Counter] = defaultdict(Counter)
    for r in rows_out:
        cls = r.get("proposal_class_name") or "unknown"
        by_cls[cls]["n"] += 1
        yr = r.get("y_reliable")
        if yr == "" or yr is None:
            by_cls[cls]["v2_missing"] += 1
        else:
            by_cls[cls][f"y_reliable_{yr}"] += 1
    with (tbl / "v2_vs_human_by_class.csv").open("w", encoding="utf-8", newline="") as f:
        wo = csv.writer(f)
        wo.writerow(["proposal_class_name", "n", "y_reliable_0", "y_reliable_1", "v2_missing"])
        for cls in sorted(by_cls.keys()):
            c = by_cls[cls]
            wo.writerow([cls, c["n"], c.get("y_reliable_0", 0), c.get("y_reliable_1", 0), c.get("v2_missing", 0)])

    # v2_vs_human_by_score_stratum
    by_str: Dict[str, Counter] = defaultdict(Counter)
    for r in rows_out:
        st = r.get("score_stratum") or "unknown"
        by_str[st]["n"] += 1
        yr = r.get("y_reliable")
        if yr == "" or yr is None:
            by_str[st]["v2_missing"] += 1
        else:
            by_str[st][f"y_reliable_{yr}"] += 1
    with (tbl / "v2_vs_human_by_score_stratum.csv").open("w", encoding="utf-8", newline="") as f:
        wo = csv.writer(f)
        wo.writerow(["score_stratum", "n", "y_reliable_0", "y_reliable_1", "v2_missing"])
        for st in sorted(by_str.keys()):
            c = by_str[st]
            wo.writerow([st, c["n"], c.get("y_reliable_0", 0), c.get("y_reliable_1", 0), c.get("v2_missing", 0)])

    # v2_vs_human_by_cross_modal_category
    by_cat: Dict[str, Counter] = defaultdict(Counter)
    for r in rows_out:
        cat = r.get("primary_diagnostic_category") or "unknown"
        by_cat[cat]["n"] += 1
        yr = r.get("y_reliable")
        if yr == "" or yr is None:
            by_cat[cat]["v2_missing"] += 1
        else:
            by_cat[cat][f"y_reliable_{yr}"] += 1
    with (tbl / "v2_vs_human_by_cross_modal_category.csv").open("w", encoding="utf-8", newline="") as f:
        wo = csv.writer(f)
        wo.writerow(["primary_diagnostic_category", "n", "y_reliable_0", "y_reliable_1", "v2_missing"])
        for cat in sorted(by_cat.keys()):
            c = by_cat[cat]
            wo.writerow([cat, c["n"], c.get("y_reliable_0", 0), c.get("y_reliable_1", 0), c.get("v2_missing", 0)])

    # recommended_v3_pressure_points
    with (tbl / "recommended_v3_pressure_points.csv").open("w", encoding="utf-8", newline="") as f:
        wo = csv.writer(f)
        wo.writerow(["likely_v3_pressure_type", "n", "example_review_ids"])
        pc: Dict[str, List[str]] = defaultdict(list)
        for r in rows_out:
            pc[r.get("likely_v3_pressure_type", "")].append(r["review_id"])
        for t in sorted(pc.keys()):
            ids = pc[t]
            wo.writerow([t, len(ids), ";".join(ids[:12])])

    n_matched = sum(1 for j in join_report if j.get("matched_v2_label"))
    exact_n = sum(1 for j in join_report if j["join_method"].startswith("exact"))
    dists = [float(j["nearest_manifest_distance"]) for j in join_report if j.get("nearest_manifest_distance")]
    summary = {
        "schema_version": "v2_human_cross_modal_crosswalk_v1",
        "run_directory": str(run_dir),
        "n_reviewed": len(rows_out),
        "matched_v2_label_count": n_matched,
        "matched_manifest_count": sum(1 for j in join_report if j.get("matched_manifest")),
        "join_exact_count": exact_n,
        "join_nearest_count": len(join_report) - exact_n,
        "nearest_manifest_distance_max": max(dists) if dists else None,
        "nearest_manifest_distance_median": float(np.median(dists)) if dists else None,
        "join_methods": dict(Counter(j["join_method"] for j in join_report)),
        "caveat": "v2 rows index offline manifest frames; live bag replay rarely matches exact signals — nearest-neighbor match in (score,IoU,wf) space can attach a different offline frame_id. Interpret v2 sign vs human with nearest_d and join_method.",
        "human_reliable_useful": sum(1 for r in rows_out if r.get("reviewer_label") == "reliable_useful"),
        "human_reliable_useful_v2_positive": sum(
            1
            for r in rows_out
            if r.get("reviewer_label") == "reliable_useful" and str(r.get("y_reliable")) == "1"
        ),
        "human_reliable_useful_v2_negative": sum(
            1
            for r in rows_out
            if r.get("reviewer_label") == "reliable_useful" and str(r.get("y_reliable")) == "0"
        ),
        "v2_label_path": str(v2_path),
        "manifest_path": str(manifest_path),
    }
    (out_dir / "crosswalk_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # FINDINGS md
    findings = _build_findings_md(summary, rows_out, join_report)
    (out_dir / "V2_HUMAN_CROSS_MODAL_CROSSWALK_FINDINGS.md").write_text(findings, encoding="utf-8")

    # plots
    if plt is not None and rows_out:
        # human vs v2
        fig, ax = plt.subplots(figsize=(5, 4))
        hu = [1 if r.get("reviewer_label") == "reliable_useful" else 0 for r in rows_out]
        amb = [1 if r.get("reviewer_label") == "ambiguous" else 0 for r in rows_out]
        yv = [float(r.get("y_reliable")) if str(r.get("y_reliable")) in ("0", "1") else 0.5 for r in rows_out]
        ax.scatter(range(25), yv, label="v2 y_reliable")
        ax.scatter(range(25), hu, alpha=0.5, label="human useful")
        ax.set_xticks(range(25))
        ax.set_xticklabels([r["review_id"] for r in rows_out], rotation=90, fontsize=6)
        ax.legend()
        ax.set_title("v2 vs human useful (per review_id order)")
        fig.tight_layout()
        fig.savefig(plots / "v2_vs_human_strip.png", dpi=120)
        plt.close(fig)

        probs = [float(r.get("prob_reliable", 0)) for r in rows_out]
        cons = [float(r.get("cross_modal_consistency_score") or 0) for r in rows_out]
        mismatch = [r.get("human_useful_but_packaged_negative") for r in rows_out]
        cols = ["#d62728" if m else "#1f77b4" for m in mismatch]
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(cons, probs, c=cols, alpha=0.8)
        ax.axhline(TAU, color="k", linestyle="--", alpha=0.5)
        ax.set_xlabel("cross_modal_consistency_score")
        ax.set_ylabel("prob_reliable")
        ax.set_title("red=human useful + packaged neg")
        fig.tight_layout()
        fig.savefig(plots / "prob_vs_consistency_mismatch.png", dpi=120)
        plt.close(fig)

    print(f"wrote {out_dir} matched_v2={n_matched}/{len(rows_out)}")
    return 0


def _build_findings_md(summary: Dict[str, Any], rows: List[Dict[str, Any]], join_report: List[Dict[str, Any]]) -> str:
    lines: List[str] = []
    lines.append("# V2 vs human vs cross-modal crosswalk — findings")
    lines.append("")
    lines.append("**Evidence bridge for 25 stratified manual-review events.** Join uses **exact** v2 keys when live signals match the training manifest; otherwise **nearest** manifest row in normalized (score, IoU, water_frac) space (`nearest_d < 2.5`). Live inference can differ from offline export — see `join_quality_report.csv`.")
    lines.append("")
    lines.append("## Join quality")
    lines.append("")
    lines.append(f"- **Matched v2 label:** {summary['matched_v2_label_count']} / {summary['n_reviewed']}")
    lines.append(f"- **Matched manifest (nearest or exact):** {summary['matched_manifest_count']} / {summary['n_reviewed']}")
    lines.append(f"- **Join methods:** `{dict(summary['join_methods'])}`")
    lines.append("")
    lines.append("## Human vs v2 (reliable_useful)")
    lines.append("")
    lines.append(
        f"- **Human `reliable_useful`:** {summary['human_reliable_useful']} — **v2 positive:** {summary['human_reliable_useful_v2_positive']}, **v2 negative:** {summary['human_reliable_useful_v2_negative']}"
    )
    lines.append("")
    lines.append("## Direct answers")
    lines.append("")
    lines.append("### 1. How many matched v2 successfully?")
    lines.append(f"**{summary['matched_v2_label_count']} / 25** (see join_quality_report for method per row).")
    lines.append("")
    lines.append("### 2. Among human reliable_useful, v2 positive vs negative?")
    lines.append(
        f"**Positive:** {summary['human_reliable_useful_v2_positive']}, **negative:** {summary['human_reliable_useful_v2_negative']} (among human-useful rows with v2 present)."
    )
    lines.append("")
    lines.append("### 3. Rope/building/person — v2 sign?")
    lines.append("See `tables/v2_vs_human_by_class.csv`.")
    lines.append("")
    lines.append("### 4. v2 rules on human-useful + model-low?")
    lines.append("Inspect `rules_fired` column in `reviewed_event_crosswalk.csv` for rows with `human_useful_but_packaged_negative`.")
    lines.append("")
    lines.append("### 5. Cross-modal consistency on those cases?")
    lines.append("Compare `cross_modal_consistency_score` vs `human_useful_but_packaged_negative` in the crosswalk CSV.")
    lines.append("")
    lines.append("### 6. Ambiguous night_bridge tugboats — v2 negative?")
    lines.append("Check `NB_HI_01`, `NB_HI_02` rows for `rules_fired` and `bag_tier`.")
    lines.append("")
    lines.append("### 7. Support for graded v3, binary v3, features, or threshold-only?")
    lines.append(
        "- **Graded v3:** Strong when human marks **useful** or **ambiguous degraded** but v2 is hard **0** with **R2/R4/R6** despite plausible geometry for class.\n"
        "- **Binary v3 rule changes:** Needed at least for **rope / night / building** semantics vs pure geometry.\n"
        "- **Cross-modal features:** Audit metrics already separate thin-rope vs conflict; adding **derived** features to training is a **separate** step after v3 spec.\n"
        "- **Threshold-only:** Insufficient when **v2 positive** but **packaged negative** (calibration) OR **v2 negative** but human useful (target mismatch)."
    )
    lines.append("")
    lines.append("### 8. Next step")
    lines.append("**Draft `configs/label_spec_reliability_v3.yaml`** (spec only — no generation) using this crosswalk + proxy study, with class/tier/degraded rules explicitly motivated by `likely_v3_pressure_type` and `rules_fired`.")
    lines.append("")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
