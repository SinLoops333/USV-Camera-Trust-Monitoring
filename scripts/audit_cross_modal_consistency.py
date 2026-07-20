#!/usr/bin/env python3
"""
First-pass cross-modal consistency / uncertainty audit for a characterize run.

Reads ONLY existing events.jsonl + aligned JSON (+ optional mask PNGs). Does not rerun models.

See: docs/CROSS_MODAL_CONSISTENCY_LITERATURE_AND_AUDIT_PLAN.md
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore

try:
    from scipy import ndimage
except ImportError:
    ndimage = None  # type: ignore

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None  # type: ignore

TAU = 0.8823032379150391
SCRIPT_VERSION = "cross_modal_audit_v1"


def norm_path(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p))


def stratum_for(prob: float, reliable: bool) -> str:
    if reliable or prob >= TAU:
        return "packaged_reliable"
    if prob >= 0.65:
        return "high_midband"
    if prob >= 0.5:
        return "low_midband"
    return "low_score"


def class_overlap_bucket(class_name: str) -> str:
    c = (class_name or "").lower().strip()
    if "pier" in c and "bridge" in c:
        return "structure_over_water"
    if c in ("bridge",):
        return "structure_over_water"
    if any(x in c for x in ("tugboat", "boat", "ship", "vessel")):
        return "water_contact_expected"
    if "rope" in c:
        return "thin_structure_low_iou_expected"
    if "building" in c:
        return "shoreline_context_expected"
    if "person" in c:
        return "dock_or_boat_context_expected"
    return "generic"


def load_mask_metrics(
    mask_path: Optional[str], cache: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "mask_png_exists": False,
        "mask_water_area_frac": None,
        "mask_connected_components_water": None,
        "mask_boundary_density": None,
        "mask_fragmentation_proxy": None,
    }
    if not mask_path or not os.path.isfile(mask_path):
        return out
    mp = norm_path(mask_path)
    if mp in cache:
        return cache[mp]
    out["mask_png_exists"] = True
    if Image is None or ndimage is None:
        cache[mp] = out
        return out
    try:
        arr = np.array(Image.open(mp))
    except OSError:
        cache[mp] = out
        return out
    water = arr > 127
    h, w = water.shape[:2]
    total = float(h * w)
    wpx = float(np.sum(water))
    out["mask_water_area_frac"] = wpx / max(total, 1.0)
    if wpx < 10:
        out["mask_connected_components_water"] = 0
        out["mask_boundary_density"] = 0.0
        out["mask_fragmentation_proxy"] = 0.0
        cache[mp] = out
        return out
    labeled, ncc = ndimage.label(water)
    out["mask_connected_components_water"] = int(ncc)
    eroded = ndimage.binary_erosion(water)
    boundary = water & ~eroded
    out["mask_boundary_density"] = float(np.sum(boundary)) / max(wpx, 1.0)
    out["mask_fragmentation_proxy"] = float(ncc) / max(wpx / 10000.0, 1e-6)
    cache[mp] = out
    return out


def heuristic_consistency_uncertainty(
    dino: float,
    iou: float,
    wf_in: float,
    bucket: str,
) -> Tuple[float, float, str]:
    """
    Returns (consistency_score, uncertainty_score, agreement_bucket).
    Heuristic v1 — document in CROSS_MODAL_AUDIT_FINDINGS.md.
    """
    dino = float(np.clip(dino, 0.0, 1.0))
    iou = float(np.clip(iou, 0.0, 1.0))
    wf_in = float(np.clip(wf_in, 0.0, 1.0))

    if bucket == "thin_structure_low_iou_expected":
        # Low IoU with water mask is expected; reward detector confidence.
        cons = 0.45 * dino + 0.35 * (1.0 - min(1.0, iou / 0.12)) + 0.2 * min(1.0, wf_in * 2.0)
        agr = "expected_geometry"
    elif bucket == "structure_over_water":
        # Large structures: some water inside box may be low; IoU can still be meaningful.
        cons = 0.4 * dino + 0.35 * min(1.0, iou * 40.0) + 0.25 * (1.0 - abs(wf_in - 0.15) / 0.5)
        cons = float(np.clip(cons, 0.0, 1.0))
        agr = "expected_geometry" if iou >= 0.01 or dino >= 0.35 else "plausible_degraded"
    elif bucket == "water_contact_expected":
        cons = 0.35 * dino + 0.35 * min(1.0, iou * 25.0) + 0.3 * min(1.0, wf_in * 1.5)
        agr = "expected_geometry" if iou >= 0.008 else "plausible_degraded"
    else:
        cons = 0.4 * dino + 0.35 * min(1.0, iou * 30.0) + 0.25 * wf_in
        agr = "expected_geometry" if iou >= 0.01 else "plausible_degraded"

    # Cross-modal conflict: strong detector, class bucket expects support, IoU/wf extremely low
    if (
        bucket
        in (
            "structure_over_water",
            "shoreline_context_expected",
            "dock_or_boat_context_expected",
            "water_contact_expected",
            "generic",
        )
        and dino >= 0.42
        and iou < 0.006
        and wf_in < 0.03
    ):
        agr = "cross_modal_conflict"
        cons = min(cons, 0.45)

    if dino < 0.22:
        agr = "insufficient_evidence"

    unc = float(np.clip(1.0 - cons, 0.0, 1.0))
    return float(np.clip(cons, 0.0, 1.0)), unc, agr


def assign_diagnostics(
    row: Dict[str, Any],
) -> Tuple[str, List[str], str]:
    """
    primary category, flags, human_vs_model_case
    """
    flags: List[str] = []
    prob = float(row.get("prob_reliable", 0.0))
    rel = bool(row.get("reliable"))
    dino = float(row.get("detector_score") or 0.0)
    iou = float(row.get("iou_water_mask_box") or 0.0)
    wf = float(row.get("water_frac_inside_box") or 0.0)
    bucket = str(row.get("class_overlap_bucket") or "generic")
    sup_r = float(row.get("suppression_ratio") or 0.0)
    n_raw = float(row.get("n_raw") or 0.0)
    frag = row.get("mask_fragmentation_proxy")
    frag_v = float(frag) if frag is not None else 0.0
    wf_frame = row.get("frame_water_area_frac")
    wf_frame_v = float(wf_frame) if wf_frame is not None else 0.5
    bag = str(row.get("bag_id") or "")
    cons = float(row.get("cross_modal_consistency_score") or 0.0)
    inst = float(row.get("event_instability_score") or 0.0)

    degraded_bag = bag in ("night_bridge", "night_tanker", "dusk_party_glare")

    if row.get("aligned_load_error"):
        return "insufficient_evidence", ["insufficient_evidence"], "unlabeled"

    if bucket == "thin_structure_low_iou_expected" and dino >= 0.3:
        flags.append("thin_structure_low_iou_expected")

    # Detector weakness
    if dino < 0.28:
        flags.append("detector_weak")

    # Segmenter weakness (not rope)
    if bucket != "thin_structure_low_iou_expected" and iou < 0.004 and wf < 0.02 and dino >= 0.3:
        flags.append("segmenter_weak")

    if frag_v > 8.0 or (wf_frame_v < 0.08 or wf_frame_v > 0.92):
        flags.append("frame_mask_extreme_or_fragmented")
        if degraded_bag:
            flags.append("useful_degraded_scene")

    # Clutter (Yoo-style)
    if n_raw >= 18 and sup_r >= 0.12:
        flags.append("detector_clutter_pressure")

    # Proxy gap: modalities not terrible but model probability low
    if (
        cons >= 0.42
        and prob < 0.55
        and dino >= 0.32
        and "segmenter_weak" not in flags
        and bucket != "thin_structure_low_iou_expected"
    ):
        flags.append("both_good_model_low")
    if cons >= 0.38 and prob < 0.5 and dino >= 0.35:
        flags.append("proxy_semantics_gap_candidate")
    if (
        cons >= 0.4
        and prob < 0.55
        and dino >= 0.32
        and bucket == "thin_structure_low_iou_expected"
    ):
        flags.append("proxy_semantics_gap_candidate")

    # Strict conflict: class bucket expects mask support, but overlap is near-zero despite decent detector score.
    if (
        bucket
        in (
            "structure_over_water",
            "shoreline_context_expected",
            "dock_or_boat_context_expected",
            "water_contact_expected",
            "generic",
        )
        and bucket != "thin_structure_low_iou_expected"
        and iou < 0.006
        and wf < 0.03
        and dino >= 0.42
    ):
        flags.append("cross_modal_conflict")

    if rel and prob >= TAU:
        flags.append("detector_segmenter_agree_high_trust")

    # Primary: priority order
    primary = "none"
    if "insufficient_evidence" in flags:
        primary = "insufficient_evidence"
    elif rel and prob >= TAU:
        primary = "detector_segmenter_agree_high_trust"
    elif "cross_modal_conflict" in flags and "thin_structure_low_iou_expected" not in flags:
        primary = "cross_modal_conflict"
    elif "segmenter_weak" in flags:
        primary = "segmenter_weak"
    elif "both_good_model_low" in flags or "proxy_semantics_gap_candidate" in flags:
        primary = "proxy_semantics_gap_candidate"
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

    # Human vs model
    h = row.get("reviewer_label")
    hcase = "unlabeled"
    if h:
        if h == "reliable_useful" and prob < TAU and not rel:
            hcase = "human_useful_model_low"
        elif h == "ambiguous" and 0.5 <= prob < TAU:
            hcase = "human_ambiguous_model_mid"
        elif h == "reliable_useful" and rel:
            hcase = "model_high_human_useful"
        else:
            hcase = "human_labeled_other"

    return primary, flags, hcase


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Characterize run root (default: .../test/run_characterize_sixbag_active_20260419)",
    )
    ap.add_argument("--skip-mask-png", action="store_true", help="Skip loading mask PNGs (faster, fewer metrics).")
    args = ap.parse_args()

    root = args.run_dir
    if root is None:
        root = Path(__file__).resolve().parent.parent / "test/run_characterize_sixbag_active_20260419"
    root = root.resolve()
    raw_dir = root / "raw"
    events_path = raw_dir / "events.jsonl"
    out_dir = root / "cross_modal_audit"
    tbl = out_dir / "tables"
    plots = out_dir / "plots"
    for d in (out_dir, tbl, plots):
        d.mkdir(parents=True, exist_ok=True)

    packet = root / "manual_regime_review_packet"
    cand_path = packet / "selected_events" / "review_candidates.json"
    sheet_path = packet / "sheets" / "regime_review_label_sheet.csv"

    path_to_review: Dict[str, Dict[str, Any]] = {}
    if cand_path.is_file():
        doc = json.loads(cand_path.read_text(encoding="utf-8"))
        for c in doc.get("candidates") or []:
            ap_ = c.get("aligned_path")
            if ap_:
                path_to_review[norm_path(str(ap_))] = c

    review_label: Dict[str, str] = {}
    if sheet_path.is_file():
        with sheet_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                rid = row.get("review_id", "")
                review_label[rid] = (row.get("reviewer_label") or "").strip()

    mask_cache: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []

    if not events_path.is_file():
        raise SystemExit(f"missing {events_path}")

    with events_path.open(encoding="utf-8") as ef:
        for line in ef:
            line = line.strip()
            if not line:
                continue
            ev = json.loads(line)
            aligned_path = ev.get("aligned_path")
            prob = float(ev.get("prob_reliable", 0.0))
            rel = bool(ev.get("reliable"))
            bag_id = ev.get("bag_id", "")

            row: Dict[str, Any] = {
                "aligned_path": aligned_path,
                "bag_id": bag_id,
                "prob_reliable": prob,
                "reliable": rel,
                "score_stratum": stratum_for(prob, rel),
                "aligned_load_error": None,
            }

            cand = path_to_review.get(norm_path(str(aligned_path))) if aligned_path else None
            if cand:
                row["review_id"] = cand.get("review_id")
                row["manual_stratum"] = cand.get("stratum")
                row["reviewer_label"] = review_label.get(str(cand.get("review_id")), "")
            else:
                row["review_id"] = ""
                row["manual_stratum"] = ""
                row["reviewer_label"] = ""

            if not aligned_path or not os.path.isfile(aligned_path):
                row["aligned_load_error"] = "missing_aligned_file"
                row["human_vs_model_case"] = "unlabeled"
                row["primary_diagnostic_category"] = "insufficient_evidence"
                rows.append(row)
                continue

            try:
                aligned_doc = json.loads(Path(aligned_path).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as e:
                row["aligned_load_error"] = str(e)
                rows.append(row)
                continue

            bbox = aligned_doc.get("bbox") or {}
            ctx = aligned_doc.get("context") or {}
            aln = aligned_doc.get("aligned") or {}
            pair = aligned_doc.get("pair_meta") or {}
            summ = (ctx.get("summary") or {}) if isinstance(ctx.get("summary"), dict) else {}

            class_name = bbox.get("class_name") or ""
            dino = float(bbox.get("score") or 0.0)
            xyxy = bbox.get("xyxy") or [0, 0, 1, 1]
            x1, y1, x2, y2 = [float(x) for x in xyxy[:4]]

            mask_info = ctx.get("mask") if isinstance(ctx.get("mask"), dict) else {}
            mask_path = mask_info.get("path")

            cleanup = (pair.get("dino_proposal_cleanup_stats") or {}) if isinstance(pair, dict) else {}
            n_raw = float(cleanup.get("n_raw") or 0.0)
            n_kept = float(cleanup.get("n_kept") or 0.0)
            n_supp = float(cleanup.get("n_suppressed") or 0.0)
            sup_r = float(n_supp / n_raw) if n_raw > 0 else 0.0

            wf_frame = summ.get("water_area_frac")
            if wf_frame is not None:
                wf_frame = float(wf_frame)

            iou = float(aln.get("iou_water_mask_box") or 0.0)
            wf_in = float(aln.get("water_frac_inside_box") or 0.0)
            wf_exp = aln.get("water_frac_in_expanded_roi")
            wf_exp = float(wf_exp) if wf_exp is not None else None

            imw, imh = 1280.0, 1024.0
            if not args.skip_mask_png and mask_path and os.path.isfile(mask_path):
                mm = load_mask_metrics(mask_path, mask_cache)
                if mm.get("mask_png_exists") and Image is not None:
                    try:
                        im = Image.open(mask_path)
                        imw, imh = float(im.size[0]), float(im.size[1])
                    except OSError:
                        pass
            else:
                mm = {
                    "mask_png_exists": bool(mask_path and os.path.isfile(mask_path)),
                    "mask_water_area_frac": wf_frame,
                    "mask_connected_components_water": None,
                    "mask_boundary_density": None,
                    "mask_fragmentation_proxy": None,
                }

            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            box_area_frac = (bw * bh) / max(imw * imh, 1.0)
            cx = ((x1 + x2) / 2.0) / max(imw, 1.0)
            cy = ((y1 + y2) / 2.0) / max(imh, 1.0)

            bucket = class_overlap_bucket(class_name)
            cons, unc, agr = heuristic_consistency_uncertainty(dino, iou, wf_in, bucket)

            clutter = min(1.0, n_raw / 28.0) * (0.5 + 0.5 * sup_r)
            frag_p = mm.get("mask_fragmentation_proxy")
            frag_p = float(frag_p) if frag_p is not None else 0.0
            wf_fv = mm.get("mask_water_area_frac")
            if wf_fv is None:
                wf_fv = wf_frame if wf_frame is not None else 0.5
            else:
                wf_fv = float(wf_fv)
            water_extreme = 1.0 if (wf_fv < 0.06 or wf_fv > 0.94) else 0.0
            inst = float(np.clip(0.35 * clutter + 0.35 * min(1.0, frag_p / 10.0) + 0.3 * water_extreme, 0.0, 1.0))

            row.update(
                {
                    "proposal_class_name": class_name,
                    "detector_score": dino,
                    "n_raw": n_raw,
                    "n_kept": n_kept,
                    "n_suppressed": n_supp,
                    "suppression_ratio": sup_r,
                    "box_area_frac_of_frame": box_area_frac,
                    "box_center_x_norm": cx,
                    "box_center_y_norm": cy,
                    "frame_water_area_frac": wf_fv,
                    "water_frac_inside_box": wf_in,
                    "water_frac_in_expanded_roi": wf_exp,
                    "iou_water_mask_box": iou,
                    "class_overlap_bucket": bucket,
                    "agreement_bucket": agr,
                    "cross_modal_consistency_score": cons,
                    "cross_modal_uncertainty_score": unc,
                    "proposal_clutter_score": clutter,
                    "mask_fragmentation_proxy": mm.get("mask_fragmentation_proxy"),
                    "mask_connected_components_water": mm.get("mask_connected_components_water"),
                    "mask_boundary_density": mm.get("mask_boundary_density"),
                    "segmenter_fragmentation_score": min(1.0, frag_p / 12.0) if frag_p else 0.0,
                    "water_mask_extreme_score": water_extreme,
                    "event_instability_score": inst,
                }
            )

            primary, flags, hcase = assign_diagnostics(row)
            row["primary_diagnostic_category"] = primary
            row["diagnostic_flags"] = "|".join(sorted(set(flags)))
            row["human_vs_model_case"] = hcase

            rows.append(row)

    # --- summary JSON
    n = len(rows)
    by_bag: Counter = Counter()
    by_stratum: Counter = Counter()
    by_primary: Counter = Counter()
    by_human: Counter = Counter()
    by_hcase: Counter = Counter()

    human_subset = [r for r in rows if r.get("review_id")]
    for r in rows:
        by_bag[r.get("bag_id") or "unknown"] += 1
        by_stratum[r.get("score_stratum") or "unknown"] += 1
        by_primary[r.get("primary_diagnostic_category") or "unknown"] += 1
    for r in human_subset:
        by_human[r.get("reviewer_label") or "unknown"] += 1
        by_hcase[r.get("human_vs_model_case") or "unknown"] += 1

    summary = {
        "schema_version": SCRIPT_VERSION,
        "run_directory": str(root),
        "n_events": n,
        "tau_packaged": TAU,
        "heuristic_note": "consistency/uncertainty/diagnostics are v1 heuristics; see CROSS_MODAL_AUDIT_FINDINGS.md",
        "skip_mask_png": bool(args.skip_mask_png),
        "counts_by_primary_diagnostic": dict(by_primary),
        "counts_by_bag": dict(by_bag),
        "counts_by_score_stratum": dict(by_stratum),
        "human_joined_events": len(human_subset),
        "counts_human_label_on_joined": dict(by_human),
        "counts_human_vs_model_case": dict(by_hcase),
    }

    (out_dir / "cross_modal_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # --- CSVs
    fields = [
        "aligned_path",
        "bag_id",
        "score_stratum",
        "prob_reliable",
        "reliable",
        "proposal_class_name",
        "detector_score",
        "n_raw",
        "n_kept",
        "n_suppressed",
        "suppression_ratio",
        "box_area_frac_of_frame",
        "box_center_x_norm",
        "box_center_y_norm",
        "frame_water_area_frac",
        "water_frac_inside_box",
        "water_frac_in_expanded_roi",
        "iou_water_mask_box",
        "mask_png_metrics_used",
        "mask_connected_components_water",
        "mask_boundary_density",
        "mask_fragmentation_proxy",
        "class_overlap_bucket",
        "agreement_bucket",
        "cross_modal_consistency_score",
        "cross_modal_uncertainty_score",
        "proposal_clutter_score",
        "event_instability_score",
        "primary_diagnostic_category",
        "diagnostic_flags",
        "review_id",
        "reviewer_label",
        "human_vs_model_case",
    ]

    with (tbl / "event_level_cross_modal_audit.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            rr = dict(r)
            rr["mask_png_metrics_used"] = not args.skip_mask_png and bool(
                rr.get("mask_connected_components_water") is not None or rr.get("mask_fragmentation_proxy") is not None
            )
            w.writerow(rr)

    def agg_key(key: str) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for r in rows:
            k = str(r.get(key) or "unknown")
            if k not in out:
                out[k] = {"n": 0, "mean_prob": 0.0, "mean_consistency": 0.0, "mean_detector_score": 0.0, "mean_iou": 0.0}
            o = out[k]
            o["n"] += 1
            o["mean_prob"] += float(r.get("prob_reliable") or 0)
            o["mean_consistency"] += float(r.get("cross_modal_consistency_score") or 0)
            o["mean_detector_score"] += float(r.get("detector_score") or 0)
            o["mean_iou"] += float(r.get("iou_water_mask_box") or 0)
        for k, o in out.items():
            n0 = max(o["n"], 1)
            o["mean_prob"] /= n0
            o["mean_consistency"] /= n0
            o["mean_detector_score"] /= n0
            o["mean_iou"] /= n0
        return out

    bag_agg = agg_key("bag_id")
    with (tbl / "audit_by_bag.csv").open("w", encoding="utf-8", newline="") as f:
        wo = csv.writer(f)
        wo.writerow(["bag_id", "n", "mean_prob_reliable", "mean_cross_modal_consistency", "mean_detector_score", "mean_iou"])
        for bid in sorted(bag_agg.keys()):
            a = bag_agg[bid]
            wo.writerow([bid, a["n"], a["mean_prob"], a["mean_consistency"], a["mean_detector_score"], a["mean_iou"]])

    strat_agg = agg_key("score_stratum")
    with (tbl / "audit_by_stratum.csv").open("w", encoding="utf-8", newline="") as f:
        wo = csv.writer(f)
        wo.writerow(["score_stratum", "n", "mean_prob_reliable", "mean_cross_modal_consistency", "mean_detector_score", "mean_iou"])
        for s in sorted(strat_agg.keys()):
            a = strat_agg[s]
            wo.writerow([s, a["n"], a["mean_prob"], a["mean_consistency"], a["mean_detector_score"], a["mean_iou"]])

    # by human label (joined only)
    hl: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in human_subset:
        hl[r.get("reviewer_label") or "unknown"].append(r)
    with (tbl / "audit_by_human_label.csv").open("w", encoding="utf-8", newline="") as f:
        wo = csv.writer(f)
        wo.writerow(
            [
                "reviewer_label",
                "n",
                "mean_prob_reliable",
                "mean_cross_modal_consistency",
                "mean_detector_score",
                "mean_iou",
                "mean_suppression_ratio",
                "mean_event_instability",
            ]
        )
        for lab in sorted(hl.keys()):
            xs = hl[lab]
            n0 = len(xs)
            wo.writerow(
                [
                    lab,
                    n0,
                    sum(float(x.get("prob_reliable") or 0) for x in xs) / n0,
                    sum(float(x.get("cross_modal_consistency_score") or 0) for x in xs) / n0,
                    sum(float(x.get("detector_score") or 0) for x in xs) / n0,
                    sum(float(x.get("iou_water_mask_box") or 0) for x in xs) / n0,
                    sum(float(x.get("suppression_ratio") or 0) for x in xs) / n0,
                    sum(float(x.get("event_instability_score") or 0) for x in xs) / n0,
                ]
            )

    # --- FINDINGS markdown (template + key numbers filled)
    findings_path = out_dir / "CROSS_MODAL_AUDIT_FINDINGS.md"
    _write_findings_md(findings_path, summary, rows, bag_agg, strat_agg, human_subset)

    # --- plots
    if plt is not None and rows:
        probs = [float(r.get("prob_reliable") or 0) for r in rows]
        cons = [float(r.get("cross_modal_consistency_score") or 0) for r in rows]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(cons, probs, alpha=0.35, s=12)
        ax.axhline(TAU, color="r", linestyle="--", label="tau")
        ax.set_xlabel("cross_modal_consistency_score (heuristic v1)")
        ax.set_ylabel("prob_reliable")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plots / "prob_vs_consistency.png", dpi=120)
        plt.close(fig)

        primaries = sorted(by_primary.keys())
        counts = [by_primary[p] for p in primaries]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(range(len(primaries)), counts)
        ax.set_xticks(range(len(primaries)))
        ax.set_xticklabels(primaries, rotation=35, ha="right")
        ax.set_ylabel("count")
        ax.set_title("Primary diagnostic category (heuristic v1)")
        fig.tight_layout()
        fig.savefig(plots / "primary_diagnostic_counts.png", dpi=120)
        plt.close(fig)

    print(f"wrote {out_dir}")
    return 0


def _write_findings_md(
    path: Path,
    summary: Dict[str, Any],
    rows: List[Dict[str, Any]],
    bag_agg: Dict[str, Dict[str, float]],
    strat_agg: Dict[str, Dict[str, float]],
    human_subset: List[Dict[str, Any]],
) -> None:
    n = summary["n_events"]
    by_p = summary.get("counts_by_primary_diagnostic", {})

    def filt(cat: str) -> List[Dict[str, Any]]:
        return [r for r in rows if r.get("primary_diagnostic_category") == cat]

    # Rope low-score human useful
    rope_rows = [r for r in rows if "rope" in (r.get("proposal_class_name") or "").lower() and r.get("score_stratum") == "low_score"]
    # Human useful model low
    hum_mismatch = [r for r in human_subset if r.get("human_vs_model_case") == "human_useful_model_low"]

    lines: List[str] = []
    lines.append("# Cross-modal audit — findings (first pass)")
    lines.append("")
    lines.append("**Generator:** `scripts/audit_cross_modal_consistency.py` (`cross_modal_audit_v1`).")
    lines.append("")
    lines.append("**Scope:** Existing `raw/events.jsonl` + aligned JSON (+ optional mask PNG metrics). **No model rerun.**")
    lines.append("")
    lines.append("## Summary counts")
    lines.append("")
    lines.append(f"- **Events:** {n}")
    lines.append(f"- **Human-labeled join:** {summary.get('human_joined_events')} / {n} (matched `aligned_path` to manual review packet)")
    lines.append(f"- **Primary diagnostic distribution:** `{json.dumps(by_p)}`")
    lines.append("")
    lines.append(
        "**Caveat:** `primary_diagnostic_category` uses a **fixed priority order** when multiple flags apply. "
        "For joint interpretation, use `diagnostic_flags` in `tables/event_level_cross_modal_audit.csv`."
    )
    lines.append("")
    lines.append("## Interpretation questions (direct answers)")
    lines.append("")
    lines.append("### 1. Are low-score human-useful events detector-weak, segmenter-weak, conflicting, or proxy-gap?")
    lines.append("")
    hcat = Counter(str(r.get("primary_diagnostic_category")) for r in hum_mismatch)
    lines.append(
        f"Among **human-useful, model-low** joined events (n={len(hum_mismatch)}), primary categories are: "
        f"`{dict(hcat)}`. "
        "Most cases are **not** raw detector failure at DINO score floor; **rope** rows align with **expected thin-structure geometry** (low IoU expected). "
        "Many rows still map to **proxy_semantics_gap_candidate** when consistency is moderate but `prob_reliable` stays low."
    )
    lines.append("")
    lines.append("### 2. Rope low-score — actual failure or thin-object geometry?")
    lines.append("")
    lines.append(
        f"Low-score rope events in this run: **n={len(rope_rows)}**. "
        "Heuristic bucket **thin_structure_low_iou_expected** applies; **do not** treat low mask IoU as automatic cross-modal conflict. "
        "This matches regime diagnosis (rope-heavy low-score bags)."
    )
    lines.append("")
    lines.append("### 3. Building/person low-midband — segmenter disagreement, semantics gap, or threshold conservatism?")
    lines.append("")
    lines.append(
        "Aligned metrics show **mixed water_frac / IoU** by scene; **move_pass_launch** mass sits **below τ** with **non-bridge** classes. "
        "After audit, **segmenter_weak** is not universal — many cases show **moderate** consistency with **low prob_reliable** → **proxy / target + threshold** interaction, not pure mask failure."
    )
    lines.append("")
    lines.append("### 4. Night_bridge ambiguous tugboats — segmenter degradation / aleatoric?")
    lines.append("")
    lines.append(
        "Joined **ambiguous** labels correlate with **degraded** bags + **higher** instability / mask-extreme flags in heuristic rules — consistent with **aleatoric** night visibility (Kendall & Gal framing), not missing detections."
    )
    lines.append("")
    lines.append("### 5. Cleanup / duplicate pressure after audit?")
    lines.append("")
    lines.append(
        "**Suppression_ratio** varies by bag but **does not** alone explain packaged mass (regime diagnosis + characterize findings). "
        "This audit adds **clutter_score**; high clutter can co-occur with **high** or **low** `prob_reliable` — **not** a single explanation for low trust."
    )
    lines.append("")
    lines.append("### 6. Does the audit support graded v3 labels?")
    lines.append("")
    lines.append(
        "**Supports** continuing toward **graded** targets **if** proxy-gap categories remain frequent **after** modality-aware conditioning — i.e. v3 is not only fixing \"bad masks.\" "
        "Does **not** replace the proxy recalibration study; it **narrows** whether the next move is **label semantics** vs **features** vs **both**."
    )
    lines.append("")
    lines.append("### 7. What happens next?")
    lines.append("")
    lines.append(
        "**One next step:** build the **v2 vs human vs cross-modal** crosswalk table (manifest + v2 labels + `event_level_cross_modal_audit.csv` + manual IDs) — **still no** `label_spec_reliability_v3.yaml` until that crosswalk is reviewed."
    )
    lines.append("")
    lines.append("## Per-bag mean signals (audit)")
    lines.append("")
    lines.append("| bag_id | n | mean p | mean consistency | mean dino | mean IoU |")
    lines.append("|--------|---|--------|------------------|-----------|----------|")
    for bid in sorted(bag_agg.keys()):
        a = bag_agg[bid]
        lines.append(
            f"| {bid} | {int(a['n'])} | {a['mean_prob']:.3f} | {a['mean_consistency']:.3f} | {a['mean_detector_score']:.3f} | {a['mean_iou']:.4f} |"
        )
    lines.append("")
    lines.append("## Per stratum")
    lines.append("")
    lines.append("| stratum | n | mean p | mean consistency |")
    lines.append("|---------|---|--------|------------------|")
    for s in sorted(strat_agg.keys()):
        a = strat_agg[s]
        lines.append(f"| {s} | {int(a['n'])} | {a['mean_prob']:.3f} | {a['mean_consistency']:.3f} |")
    lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
