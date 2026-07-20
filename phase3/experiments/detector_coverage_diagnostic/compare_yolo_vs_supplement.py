#!/usr/bin/env python3
"""
Compare YOLO11 proposal JSONs vs supplemental Grounding DINO JSONs on the six-bag corpus.

Reads legacy_waterseg water masks for box–water IoU (same geometry as paired alignment).
Writes quantitative JSON + markdown tables + curated overlay PNGs.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import cv2
import numpy as np
import yaml

from paired.alignment.proposal_context import _iou_box_water, _water_frac_in_rect
from paired.schemas.proposal import ProposalBranchOutput


def _percentiles(xs: List[float], ps: Tuple[int, ...] = (5, 25, 50, 75, 95)) -> Dict[str, float]:
    if not xs:
        return {f"p{p}": 0.0 for p in ps}
    a = np.array(xs, dtype=np.float64)
    return {f"p{p}": float(np.percentile(a, p)) for p in ps}


def _box_area_frac(xyxy: Tuple[float, float, float, float], w: int, h: int) -> float:
    x1, y1, x2, y2 = xyxy
    return float(max(0, x2 - x1) * max(0, y2 - y1) / max(1, w * h))


def _load_proposal_json(path: str) -> ProposalBranchOutput:
    with open(path, "r", encoding="utf-8") as f:
        return ProposalBranchOutput.from_dict(json.load(f))


def _frame_metrics(
    prop: ProposalBranchOutput,
    water_u8: Optional[np.ndarray],
) -> Dict[str, Any]:
    w, h = prop.image_width, prop.image_height
    scores: List[float] = []
    areas: List[float] = []
    ious: List[float] = []
    wfracs: List[float] = []
    water_touch: List[bool] = []

    for p in prop.proposals:
        b = p.bbox
        scores.append(b.score)
        areas.append(_box_area_frac(b.xyxy, w, h))
        if water_u8 is not None:
            x1, y1, x2, y2 = b.xyxy
            rect = (
                int(max(0, min(w - 1, round(x1)))),
                int(max(0, min(h - 1, round(y1)))),
                int(max(0, min(w, round(x2)))),
                int(max(0, min(h, round(y2)))),
            )
            if rect[2] <= rect[0]:
                rect = (rect[0], rect[1], min(w, rect[0] + 1), rect[3])
            if rect[3] <= rect[1]:
                rect = (rect[0], rect[1], rect[2], min(h, rect[1] + 1))
            ious.append(_iou_box_water(water_u8, rect))
            wf = _water_frac_in_rect(water_u8, rect)
            wfracs.append(wf)
            water_touch.append(wf >= 0.05 or ious[-1] >= 0.02)

    return {
        "n": len(prop.proposals),
        "scores": scores,
        "area_fracs": areas,
        "ious": ious,
        "water_fracs": wfracs,
        "any_water_touch": any(water_touch) if water_touch else False,
        "max_iou": max(ious) if ious else 0.0,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
    }


def _draw_overlay(
    bgr: np.ndarray,
    yolo: ProposalBranchOutput,
    sup: ProposalBranchOutput,
    *,
    water_u8: Optional[np.ndarray],
) -> np.ndarray:
    vis = bgr.copy()
    if water_u8 is not None:
        wm = (water_u8 > 0).astype(np.float32)
        colored = np.zeros_like(vis, dtype=np.float32)
        colored[:, :, 1] = wm * 120
        vis = np.clip(vis.astype(np.float32) * 0.65 + colored, 0, 255).astype(np.uint8)

    for p in yolo.proposals:
        x1, y1, x2, y2 = [int(round(x)) for x in p.bbox.xyxy]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 2)
    for p in sup.proposals:
        x1, y1, x2, y2 = [int(round(x)) for x in p.bbox.xyxy]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 64, 255), 1)
    cv2.putText(vis, "YOLO11 orange", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
    cv2.putText(vis, "GroundingDINO magenta", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 64, 255), 2)
    return vis


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config.yaml"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    root = cfg["project_root"]

    frame_mf = os.path.join(root, "data/paired/frame_paired_manifest.jsonl")
    yolo_sub = cfg["yolo11_proposals_subdir"]
    yolo_dir = yolo_sub if os.path.isabs(yolo_sub) else os.path.join(root, yolo_sub)
    sup_rel = cfg["outputs"]["proposals_subdir"]
    sup_dir = sup_rel if os.path.isabs(sup_rel) else os.path.join(root, sup_rel)

    report_root = os.path.join(os.path.dirname(__file__), "outputs", "report")
    os.makedirs(report_root, exist_ok=True)
    overlay_root = os.path.join(os.path.dirname(__file__), "outputs", "overlays_curated")
    for sub in (
        "yolo_empty_sup_nonempty",
        "both_nonempty",
        "both_empty",
        "high_sup_low_water_iou",
        "maritime_labels_examples",
    ):
        os.makedirs(os.path.join(overlay_root, sub), exist_ok=True)

    rows: List[Dict[str, Any]] = []
    by_bag: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    all_y_scores: List[float] = []
    all_s_scores: List[float] = []
    all_y_areas: List[float] = []
    all_s_areas: List[float] = []
    all_y_ious: List[float] = []
    all_s_ious: List[float] = []

    y_label_dist: Counter = Counter()
    s_label_dist: Counter = Counter()

    curated: Dict[str, List[str]] = defaultdict(list)
    manifest_by_fid: Dict[str, dict] = {}

    with open(frame_mf, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            fid = rec["frame_id"]
            bag = rec["bag_id"]
            mask_path = rec["context_mask_path"]
            mpath = mask_path if os.path.isabs(mask_path) else os.path.join(root, mask_path)
            water = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)

            ypath = os.path.join(yolo_dir, f"{fid}.json")
            spath = os.path.join(sup_dir, f"{fid}.json")
            if not os.path.isfile(ypath) or not os.path.isfile(spath):
                continue

            yolo = _load_proposal_json(ypath)
            sup = _load_proposal_json(spath)

            my = _frame_metrics(yolo, water)
            ms = _frame_metrics(sup, water)

            for p in yolo.proposals:
                y_label_dist[p.bbox.class_name or str(p.bbox.class_id)] += 1
            for p in sup.proposals:
                s_label_dist[p.bbox.class_name] += 1

            all_y_scores.extend(my["scores"])
            all_s_scores.extend(ms["scores"])
            all_y_areas.extend(my["area_fracs"])
            all_s_areas.extend(ms["area_fracs"])
            all_y_ious.extend(my["ious"])
            all_s_ious.extend(ms["ious"])

            row = {
                "frame_id": fid,
                "bag_id": bag,
                "yolo_n": my["n"],
                "sup_n": ms["n"],
                "yolo_nonempty": my["n"] > 0,
                "sup_nonempty": ms["n"] > 0,
                "yolo_max_iou": my["max_iou"],
                "sup_max_iou": ms["max_iou"],
                "yolo_any_water_touch": my["any_water_touch"],
                "sup_any_water_touch": ms["any_water_touch"],
            }
            rows.append(row)
            by_bag[bag].append(row)
            manifest_by_fid[fid] = rec

            fp = rec["frame_path"]
            abs_fp = fp if os.path.isabs(fp) else os.path.join(root, fp)
            bgr = cv2.imread(abs_fp)

            if bgr is not None:
                if my["n"] == 0 and ms["n"] > 0:
                    curated["yolo_empty_sup_nonempty"].append(fid)
                elif my["n"] > 0 and ms["n"] > 0:
                    curated["both_nonempty"].append(fid)
                elif my["n"] == 0 and ms["n"] == 0:
                    curated["both_empty"].append(fid)
                if ms["n"] > 0 and ms["max_iou"] < 0.01 and my["max_iou"] < 0.01:
                    curated["high_sup_low_water_iou"].append(fid)

    n_frames = len(rows)
    if n_frames == 0:
        print("No paired rows; run supplemental inference first.", file=sys.stderr)
        return 1

    def _summ(name: str, rs: List[Dict[str, Any]]) -> Dict[str, Any]:
        nf = len(rs)
        y_ne = sum(1 for r in rs if r["yolo_nonempty"])
        s_ne = sum(1 for r in rs if r["sup_nonempty"])
        y_z = sum(1 for r in rs if not r["yolo_nonempty"])
        s_z = sum(1 for r in rs if not r["sup_nonempty"])
        y_only_empty = sum(1 for r in rs if not r["yolo_nonempty"] and r["sup_nonempty"])
        sup_recover = y_only_empty / max(1, y_z) if y_z else 0.0
        avg_y = float(np.mean([r["yolo_n"] for r in rs]))
        avg_s = float(np.mean([r["sup_n"] for r in rs]))
        y_touch = sum(1 for r in rs if r["yolo_any_water_touch"])
        s_touch = sum(1 for r in rs if r["sup_any_water_touch"])
        y_mi = [r["yolo_max_iou"] for r in rs]
        s_mi = [r["sup_max_iou"] for r in rs]
        return {
            "scope": name,
            "n_frames": nf,
            "yolo_frames_with_det": y_ne,
            "sup_frames_with_det": s_ne,
            "frac_yolo_zero_det": y_z / max(1, nf),
            "frac_sup_zero_det": s_z / max(1, nf),
            "frames_yolo_empty_sup_nonempty": y_only_empty,
            "frac_yolo_empty_recovered_by_sup": sup_recover,
            "avg_proposals_yolo": avg_y,
            "avg_proposals_sup": avg_s,
            "frames_any_yolo_water_touch": y_touch,
            "frames_any_sup_water_touch": s_touch,
            "frac_any_yolo_water_touch": y_touch / max(1, nf),
            "frac_any_sup_water_touch": s_touch / max(1, nf),
            "yolo_max_iou_per_frame": _percentiles(y_mi),
            "sup_max_iou_per_frame": _percentiles(s_mi),
        }

    summary = {
        "overall": _summ("overall", rows),
        "per_bag": {bag: _summ(bag, br) for bag, br in sorted(by_bag.items())},
        "score_percentiles": {
            "yolo_proposal_scores": _percentiles(all_y_scores),
            "sup_proposal_scores": _percentiles(all_s_scores),
        },
        "area_frac_percentiles": {
            "yolo": _percentiles(all_y_areas),
            "sup": _percentiles(all_s_areas),
        },
        "per_proposal_iou_percentiles": {
            "yolo": _percentiles(all_y_ious),
            "sup": _percentiles(all_s_ious),
        },
        "yolo_class_histogram_top": y_label_dist.most_common(20),
        "sup_label_histogram_top": s_label_dist.most_common(30),
    }

    out_json = os.path.join(report_root, "yolo11_vs_grounding_dino_comparison.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # --- Markdown tables ---
    md_lines = [
        "# YOLO11 vs Grounding DINO (supplemental) — six-bag benchmark",
        "",
        f"Frames compared: **{n_frames}** (from `frame_paired_manifest.jsonl`).",
        "",
        "## Overall",
        "",
        "| Metric | YOLO11 | Grounding DINO (supp.) |",
        "|--------|--------|------------------------|",
    ]
    o = summary["overall"]
    md_lines.append(f"| Frames with ≥1 detection | {o['yolo_frames_with_det']} | {o['sup_frames_with_det']} |")
    md_lines.append(f"| Fraction zero-det frames | {o['frac_yolo_zero_det']:.3f} | {o['frac_sup_zero_det']:.3f} |")
    md_lines.append(f"| Avg proposals / frame | {o['avg_proposals_yolo']:.3f} | {o['avg_proposals_sup']:.3f} |")
    md_lines.append(
        f"| Frames w/ any proposal touching water (heuristic) | {o['frac_any_yolo_water_touch']:.3f} | {o['frac_any_sup_water_touch']:.3f} |"
    )
    md_lines.append(
        f"| YOLO-empty frames where sup has ≥1 det | **{o['frames_yolo_empty_sup_nonempty']}** | — |"
    )
    md_lines.append(
        f"| Share of YOLO-empty frames recovered by sup | — | **{o['frac_yolo_empty_recovered_by_sup']:.3f}** |"
    )
    md_lines.append("")
    md_lines.append("### Max box–water IoU per frame (percentiles)")
    md_lines.append("")
    md_lines.append("| | YOLO11 | Sup |")
    md_lines.append("|---|--------|-----|")
    for k in ("p5", "p50", "p95"):
        md_lines.append(
            f"| {k} | {o['yolo_max_iou_per_frame'][k]:.4f} | {o['sup_max_iou_per_frame'][k]:.4f} |"
        )
    md_lines.append("")
    md_lines.append("## Per bag")
    md_lines.append("")
    md_lines.append("| bag | n | YOLO ≥1 | sup ≥1 | frac YOLO zero | frac sup zero | avg # YOLO | avg # sup |")
    md_lines.append("|-----|---|---------|--------|----------------|---------------|------------|-----------|")
    for bag, ob in sorted(summary["per_bag"].items()):
        md_lines.append(
            f"| {bag} | {ob['n_frames']} | {ob['yolo_frames_with_det']} | {ob['sup_frames_with_det']} | "
            f"{ob['frac_yolo_zero_det']:.2f} | {ob['frac_sup_zero_det']:.2f} | "
            f"{ob['avg_proposals_yolo']:.2f} | {ob['avg_proposals_sup']:.2f} |"
        )

    md_path = os.path.join(report_root, "comparison_tables.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))

    # --- Save curated overlays (sample up to N each) ---
    def _save_samples(cat: str, fids: List[str], n: int = 8) -> None:
        random.shuffle(fids)
        for fid in fids[:n]:
            mrec = manifest_by_fid.get(fid)
            if mrec is None:
                continue
            fp = mrec["frame_path"]
            abs_fp = fp if os.path.isabs(fp) else os.path.join(root, fp)
            bgr = cv2.imread(abs_fp)
            if bgr is None:
                continue
            mask_path = mrec["context_mask_path"]
            mpath = mask_path if os.path.isabs(mask_path) else os.path.join(root, mask_path)
            water = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
            yolo = _load_proposal_json(os.path.join(yolo_dir, f"{fid}.json"))
            sup = _load_proposal_json(os.path.join(sup_dir, f"{fid}.json"))
            vis = _draw_overlay(bgr, yolo, sup, water_u8=water)
            out_p = os.path.join(overlay_root, cat, f"{fid}.png")
            cv2.imwrite(out_p, vis)

    for cat, fids in curated.items():
        if fids:
            _save_samples(cat, list(fids), n=10)

    # Maritime-like labels: vessels / nav aids
    maritime_kw = ("boat", "ship", "vessel", "barge", "buoy", "channel", "dock", "pier", "wharf", "mast", "sail")
    maritime_examples: List[str] = []
    for fid in manifest_by_fid:
        spath = os.path.join(sup_dir, f"{fid}.json")
        if not os.path.isfile(spath):
            continue
        sup = _load_proposal_json(spath)
        for p in sup.proposals:
            ln = (p.bbox.class_name or "").lower()
            if any(k in ln for k in maritime_kw):
                maritime_examples.append(fid)
                break
        if len(maritime_examples) >= 80:
            break
    _save_samples("maritime_labels_examples", maritime_examples, n=10)

    print(f"Wrote {out_json}")
    print(f"Wrote {md_path}")
    print(f"Curated overlays under {overlay_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
