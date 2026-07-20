#!/usr/bin/env python3
"""
Build 15-event manual adjudication packet from stratified midband artifacts.

Visuals per adjudication_id (under manual_adjudication_packet/visuals/<id>/):
  - selected_scored_panel.png — single scored proposal + mask tint (not full DINO field)
  - full_dino_overlay.png — bag frame + ALL Grounding DINO proposals (re-inference)
  - full_dino_plus_mask_overlay.png — water mask tint + all DINO boxes
  - selected_vs_full_side_by_side.png — selected panel | full DINO+mask

Repro from repo root (camera_phase3_restart):
  python3 scripts/build_manual_adjudication_packet.py test/run_benchmark_full_20260416
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent


def _bundle():
    spec = importlib.util.spec_from_file_location(
        "phase3_evidence_bundle", SCRIPT_DIR / "package_phase3_evidence_bundle.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    return mod


def enrich(aligned_path: str) -> Dict[str, Any]:
    try:
        d = json.loads(Path(aligned_path).read_text(encoding="utf-8"))
    except Exception:
        return {}
    bb = d.get("bbox") or {}
    ctx = d.get("context") or {}
    summ = ctx.get("summary") or {}
    return {
        "proposal_class_name": bb.get("class_name"),
        "proposal_score": bb.get("score"),
        "water_area_frac": summ.get("water_area_frac"),
    }


def pick_spread(evs: List[Dict[str, Any]], k: int = 3) -> List[Dict[str, Any]]:
    s = sorted(evs, key=lambda e: float(e["prob_reliable"]))
    n = len(s)
    if n == 0:
        return []
    if n <= k:
        return s
    return [s[0], s[n // 2], s[-1]]


def _iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ba = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = aa + ba - inter
    return float(inter / union) if union > 0 else 0.0


def match_highlight_proposal(
    proposals: List[Any], sel_xyxy: Tuple[float, float, float, float], aligned_idx: int
) -> Optional[int]:
    if not proposals:
        return None
    if 0 <= aligned_idx < len(proposals):
        if _iou_xyxy(proposals[aligned_idx].bbox.xyxy, sel_xyxy) >= 0.4:
            return aligned_idx
    best_i, best_v = None, 0.0
    for i, pr in enumerate(proposals):
        v = _iou_xyxy(pr.bbox.xyxy, sel_xyxy)
        if v > best_v:
            best_v, best_i = v, i
    return best_i if best_i is not None and best_v >= 0.15 else None


def render_selected_scored_panel(bundle: Any, manifest: Dict[str, Any], ev: Dict[str, Any], bag_path: str, cv2: Any) -> Any:
    ap = str(ev["aligned_path"])
    ad = json.loads(Path(ap).read_text(encoding="utf-8"))
    bbox = (ad.get("bbox") or {}).get("xyxy")
    if not bbox or len(bbox) != 4:
        raise ValueError("no bbox")
    ts = float((ad.get("context") or {}).get("timestamp_sec", 0.0))
    mask_path = str(((ad.get("context") or {}).get("mask") or {}).get("path") or "")
    topic = str(manifest.get("image_topic", "/center_camera/image_color/compressed"))
    prob = float(ev["prob_reliable"])
    rel = bool(ev["reliable"])
    bid = str(ev["bag_id"])
    bgr = bundle._try_bag_frame(bag_path, ts, topic) if bag_path and os.path.isfile(bag_path) else None
    mask = bundle._load_mask(mask_path, cv2)
    return bundle.draw_evidence_panel(bgr, mask, bbox, prob, rel, bid, cv2)


def blend_mask_bgr(bgr: Any, mask: Any, cv2: Any) -> Any:
    """Match package_phase3_evidence_bundle water-tint convention."""
    h, w = bgr.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    heat = np.zeros_like(bgr)
    heat[:, :, 1] = mask
    heat[:, :, 2] = mask
    return cv2.addWeighted(bgr, 0.65, heat, 0.35, 0)


def draw_proposals_on_bgr(
    bgr: Any,
    proposals: List[Any],
    cv2: Any,
    highlight_idx: Optional[int],
    title: str,
) -> Any:
    vis = bgr.copy()
    h, w = vis.shape[:2]
    n = len(proposals)
    for i, pr in enumerate(proposals):
        bb = pr.bbox
        x1, y1, x2, y2 = [int(round(v)) for v in bb.xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if highlight_idx is not None and i == highlight_idx:
            color = (0, 255, 0)
            thickness = 3
        else:
            color = (0, 140, 255)
            thickness = 1
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        short = (bb.class_name or "?")[:18].replace("\n", " ")
        lab = f"{i} {short} {bb.score:.2f}"
        cv2.putText(vis, lab, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)
    cv2.putText(vis, title[:90], (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.putText(vis, f"DINO proposals (post-cleanup) n={n}", (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 255, 200), 1)
    return vis


def hstack_images(cv2: Any, a: Any, b: Any) -> Any:
    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]
    if ha != hb:
        scale = ha / hb
        b = cv2.resize(b, (int(wb * scale), ha))
        hb = ha
    return cv2.hconcat([a, b])


def load_proposal_adapter_for_packet(project_root: Path, device: str):
    sys.path.insert(0, str(project_root))
    import yaml
    from paired.adapters.proposal_factory import load_proposal_adapter

    cfg_path = project_root / "configs" / "paired_stack.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    prop_cfg = cfg.get("proposal_branch") or {}
    if str(prop_cfg.get("impl")) != "grounding_dino":
        raise RuntimeError("packet full-DINO visuals require proposal_branch.impl: grounding_dino in paired_stack.yaml")
    return load_proposal_adapter(prop_cfg, str(project_root), device)


def read_label_sheet(path: Path) -> Dict[str, Dict[str, str]]:
    if not path.is_file():
        return {}
    out: Dict[str, Dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            aid = row.get("adjudication_id", "")
            if aid:
                out[aid] = {
                    "reviewer_label": row.get("reviewer_label") or "",
                    "reviewer_confidence": row.get("reviewer_confidence") or "",
                    "reviewer_notes": row.get("reviewer_notes") or "",
                }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--device", default="cuda", help="cuda or cpu for Grounding DINO re-inference")
    args = ap.parse_args()
    run_dir = args.run_dir.resolve()
    strat_dir = run_dir / "midband_stratified_review"
    manifest_path = run_dir / "run_manifest.json"
    if not strat_dir.is_dir() or not manifest_path.is_file():
        print("need midband_stratified_review/ and run_manifest.json", file=sys.stderr)
        sys.exit(1)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    project_root = Path(manifest.get("phase3_project_root") or PROJECT_ROOT).resolve()
    tau_pkg = float((manifest.get("operating_point") or {}).get("decision_threshold") or 0.0)
    bag_paths = {b["bag_id"]: b["path"] for b in manifest.get("bags", []) if "bag_id" in b and "path" in b}

    def load_jsonl(name: str) -> List[Dict[str, Any]]:
        p = strat_dir / name
        rows = []
        with p.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    high = load_jsonl("high_midband_events.jsonl")
    low = load_jsonl("low_midband_events.jsonl")

    nb = sorted([e for e in high if e["bag_id"] == "night_bridge"], key=lambda e: float(e["prob_reliable"]))
    dm = [e for e in high if e["bag_id"] == "dusk_mooring"]
    dpg = [e for e in high if e["bag_id"] == "dusk_party_glare"]
    if len(nb) != 7 or len(dm) != 1 or len(dpg) != 1:
        print(f"unexpected high-midband counts: nb={len(nb)} dm={len(dm)} dpg={len(dpg)}", file=sys.stderr)
        sys.exit(1)

    nt_low = [e for e in low if e["bag_id"] == "night_tanker"]
    mpl_low = [e for e in low if e["bag_id"] == "move_pass_launch"]
    nt_pick = pick_spread(nt_low, 3)
    mpl_pick = pick_spread(mpl_low, 3)
    if len(nt_pick) != 3 or len(mpl_pick) != 3:
        print(f"need 3 nt and 3 mpl low-midband; got {len(nt_pick)} {len(mpl_pick)}", file=sys.stderr)
        sys.exit(1)

    candidates: List[Dict[str, Any]] = []
    for i, e in enumerate(nb, start=1):
        candidates.append({"adjudication_id": f"NB_HI_{i:02d}", "event": e})
    candidates.append({"adjudication_id": "DM_HI_01", "event": dm[0]})
    candidates.append({"adjudication_id": "DPG_HI_01", "event": dpg[0]})
    for i, e in enumerate(nt_pick, start=1):
        candidates.append({"adjudication_id": f"NT_LO_{i:02d}", "event": e})
    for i, e in enumerate(mpl_pick, start=1):
        candidates.append({"adjudication_id": f"MPL_LO_{i:02d}", "event": e})

    root = run_dir / "manual_adjudication_packet"
    sub = {
        "selected_events": root / "selected_events",
        "visuals": root / "visuals",
        "json": root / "json",
        "sheets": root / "sheets",
        "notes": root / "notes",
    }
    for d in sub.values():
        d.mkdir(parents=True, exist_ok=True)

    rows_out: List[Dict[str, Any]] = []
    for c in candidates:
        e = c["event"]
        ex = enrich(str(e["aligned_path"]))
        rows_out.append(
            {
                "adjudication_id": c["adjudication_id"],
                "bag_id": e["bag_id"],
                "stratum": e["midband_stratum"],
                "prob_reliable": float(e["prob_reliable"]),
                "packaged_threshold": tau_pkg,
                "aligned_path": e["aligned_path"],
                "proposal_class_name": ex.get("proposal_class_name"),
                "proposal_score": ex.get("proposal_score"),
                "water_area_frac": ex.get("water_area_frac"),
            }
        )

    master = {
        "schema_version": "phase3_manual_adjudication_packet_v2",
        "run_directory": str(run_dir),
        "n_events": len(rows_out),
        "visual_artifacts": {
            "per_adjudication_dir": "visuals/<adjudication_id>/",
            "files": [
                "selected_scored_panel.png",
                "full_dino_overlay.png",
                "full_dino_plus_mask_overlay.png",
                "selected_vs_full_side_by_side.png",
            ],
            "full_dino_note": "full_dino_* are from Grounding DINO re-inference on the bag frame at aligned timestamp (paired_stack.yaml), after conservative same-class proposal_cleanup if enabled there.",
        },
        "selection_rule": {
            "core": "all night_bridge high-midband (7), dusk_mooring high (1), dusk_party_glare high (1)",
            "control": "3 night_tanker + 3 move_pass_launch low-midband (min/median/max p)",
        },
        "candidates": rows_out,
    }
    (sub["selected_events"] / "adjudication_candidates.json").write_text(
        json.dumps(master, indent=2) + "\n", encoding="utf-8"
    )

    csv_fields = list(rows_out[0].keys()) if rows_out else []
    with (sub["selected_events"] / "adjudication_candidates.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in rows_out:
            w.writerow(r)

    preserved = read_label_sheet(sub["sheets"] / "adjudication_label_sheet.csv")
    sheet_fields = [
        "adjudication_id",
        "bag_id",
        "stratum",
        "prob_reliable",
        "proposal_class_name",
        "reviewer_label",
        "reviewer_confidence",
        "reviewer_notes",
    ]
    with (sub["sheets"] / "adjudication_label_sheet.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sheet_fields, extrasaction="ignore")
        w.writeheader()
        for r in rows_out:
            aid = r["adjudication_id"]
            prev = preserved.get(aid, {})
            w.writerow(
                {
                    "adjudication_id": aid,
                    "bag_id": r["bag_id"],
                    "stratum": r["stratum"],
                    "prob_reliable": r["prob_reliable"],
                    "proposal_class_name": r.get("proposal_class_name"),
                    "reviewer_label": prev.get("reviewer_label", ""),
                    "reviewer_confidence": prev.get("reviewer_confidence", ""),
                    "reviewer_notes": prev.get("reviewer_notes", ""),
                }
            )

    (sub["notes"] / "PANELS_README.txt").write_text(
        "Per adjudication_id, folder visuals/<id>/ contains:\n"
        "  selected_scored_panel.png — ONE scored proposal + mask (for reliability context only).\n"
        "  full_dino_overlay.png — Grounding DINO proposals on the bag frame (re-inference; paired_stack proposal_cleanup applied when enabled).\n"
        "  full_dino_plus_mask_overlay.png — same + Mask2Former water tint (spatial context).\n"
        "  selected_vs_full_side_by_side.png — selected panel | full DINO+mask.\n"
        "Use only visuals/<adjudication_id>/ (v2); a former flat panels/ folder is not part of the packet.\n",
        encoding="utf-8",
    )

    instructions = """# Manual adjudication packet (15 events) — v2 visuals

## What this is
Suppressed midband events for human judgment: compare **strong high-midband** vs **low-midband** controls.

## Visuals (use these)
For each `adjudication_id`, open folder **`visuals/<adjudication_id>/`**:

| File | Meaning |
|------|---------|
| `selected_scored_panel.png` | Single **scored** proposal + water tint (what the reliability head saw). |
| `full_dino_overlay.png` | **Full Grounding DINO proposal field** for that frame (all boxes, re-run on bag image). |
| `full_dino_plus_mask_overlay.png` | Full DINO boxes on **water-mask** tint — main view for overlap / shoreline reasoning. |
| `selected_vs_full_side_by_side.png` | Selected panel **\| ** full DINO+mask. |

`json/<id>.json` is the aligned record (one chosen proposal + context paths).

## Machine-readable list
- `selected_events/adjudication_candidates.json` / `.csv`

## Labels
Edit `sheets/adjudication_label_sheet.csv` (reviewer columns preserved on regenerate).

## Reviewer labels
- `plausible_latent_positive` — meaningful signal; possible over-suppression at packaged τ.
- `ambiguous`
- `likely_not_useful`

## Confidence
1 = low, 2 = medium, 3 = high.

## Order
Review **`visuals/NB_HI_*`** and **`DM_HI_01`**, **`DPG_HI_01`** with **full DINO+mask** first, then controls **`NT_LO_*`**, **`MPL_LO_*`**.
"""
    (sub["notes"] / "INSTRUCTIONS.md").write_text(instructions, encoding="utf-8")

    bundle = _bundle()
    cv2 = bundle._try_cv2()
    panel_notes: List[str] = []
    report: Dict[str, Any] = {
        "schema_version": "adjudication_visual_report_v1",
        "project_root": str(project_root),
        "device_requested": args.device,
        "events": [],
    }

    proposal_adapter = None
    try:
        proposal_adapter = load_proposal_adapter_for_packet(project_root, args.device)
    except Exception as ex:
        panel_notes.append(f"Grounding DINO adapter failed to load: {ex}")

    for c in candidates:
        aid = c["adjudication_id"]
        e = c["event"]
        ap = str(e["aligned_path"])
        vdir = sub["visuals"] / aid
        vdir.mkdir(parents=True, exist_ok=True)

        ev_report: Dict[str, Any] = {
            "adjudication_id": aid,
            "status": "ok",
            "n_dino_proposals": None,
            "n_dino_proposals_raw": None,
            "dino_proposal_cleanup_stats": None,
            "errors": [],
        }

        jdst = sub["json"] / f"{aid}.json"
        if os.path.isfile(ap):
            shutil.copy2(ap, jdst)
        else:
            ev_report["errors"].append("missing aligned JSON")
            ev_report["status"] = "partial"

        if cv2 is None:
            ev_report["errors"].append("no OpenCV")
            ev_report["status"] = "failed"
            report["events"].append(ev_report)
            continue

        bp = bag_paths.get(str(e["bag_id"]), "")
        ad = json.loads(Path(ap).read_text(encoding="utf-8")) if os.path.isfile(ap) else {}
        ts = float((ad.get("context") or {}).get("timestamp_sec", 0.0))
        topic = str(manifest.get("image_topic", "/center_camera/image_color/compressed"))
        mask_path = str(((ad.get("context") or {}).get("mask") or {}).get("path") or "")
        sel_bbox = (ad.get("bbox") or {}).get("xyxy")
        aligned_idx = int(ad.get("proposal_index", 0))
        frame_id = str(ad.get("frame_id", aid))

        # 1) Selected scored panel
        try:
            panel = render_selected_scored_panel(bundle, manifest, e, bp, cv2)
            cap = f"{aid} SELECTED SCORED ONLY p={float(e['prob_reliable']):.3f}"
            cv2.putText(panel, cap[:95], (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 255, 220), 2)
            cv2.imwrite(str(vdir / "selected_scored_panel.png"), panel)
        except Exception as ex:
            ev_report["errors"].append(f"selected_scored_panel: {ex}")

        bgr = bundle._try_bag_frame(bp, ts, topic) if bp and os.path.isfile(bp) else None
        if bgr is None:
            ev_report["errors"].append("no bag frame")
            ev_report["status"] = "failed" if not ev_report["errors"] else ev_report["status"]
            report["events"].append(ev_report)
            continue

        mask = bundle._load_mask(mask_path, cv2)
        base_mask_vis = blend_mask_bgr(bgr, mask, cv2) if mask is not None else bgr.copy()

        if proposal_adapter is None:
            ev_report["errors"].append("no proposal adapter")
            ev_report["status"] = "failed"
            report["events"].append(ev_report)
            continue

        try:
            prop_out = proposal_adapter.predict_frame(
                bgr,
                frame_id=frame_id,
                bag_id=str(e["bag_id"]),
                timestamp_sec=ts,
                source_frame_path="adjudication_packet",
            )
            proposals = prop_out.proposals
            ev_report["n_dino_proposals"] = len(proposals)
            stats = (prop_out.branch_meta or {}).get("dino_proposal_cleanup_stats")
            ev_report["dino_proposal_cleanup_stats"] = stats
            if isinstance(stats, dict):
                ev_report["n_dino_proposals_raw"] = stats.get("n_raw")
            sel_xyxy = tuple(float(x) for x in sel_bbox) if sel_bbox and len(sel_bbox) == 4 else (0, 0, 0, 0)
            hi = match_highlight_proposal(proposals, sel_xyxy, aligned_idx) if sel_bbox else None

            dino_vis = draw_proposals_on_bgr(
                bgr, proposals, cv2, hi, f"{aid} FULL DINO (all proposals)"
            )
            cv2.imwrite(str(vdir / "full_dino_overlay.png"), dino_vis)

            dino_mask = draw_proposals_on_bgr(
                base_mask_vis, proposals, cv2, hi, f"{aid} FULL DINO + water mask"
            )
            cv2.imwrite(str(vdir / "full_dino_plus_mask_overlay.png"), dino_mask)

            if os.path.isfile(str(vdir / "selected_scored_panel.png")):
                sel_img = cv2.imread(str(vdir / "selected_scored_panel.png"))
                if sel_img is not None:
                    sbs = hstack_images(cv2, sel_img, dino_mask)
                    cv2.putText(
                        sbs,
                        "LEFT: selected scored | RIGHT: full DINO + mask",
                        (8, sbs.shape[0] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (255, 255, 0),
                        1,
                    )
                    cv2.imwrite(str(vdir / "selected_vs_full_side_by_side.png"), sbs)
        except Exception as ex:
            ev_report["errors"].append(f"full_dino: {ex}")
            ev_report["status"] = "partial"

        if ev_report["errors"]:
            ev_report["status"] = "partial" if ev_report["status"] == "ok" else ev_report["status"]
        report["events"].append(ev_report)

    (sub["selected_events"] / "adjudication_visual_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    if panel_notes:
        (sub["notes"] / "generation_notes.txt").write_text("\n".join(panel_notes) + "\n", encoding="utf-8")

    ok = sum(1 for x in report["events"] if x.get("n_dino_proposals") is not None)
    print(f"[adjudication_packet] wrote {root}; full DINO ok for {ok}/{len(candidates)} events")


if __name__ == "__main__":
    main()
