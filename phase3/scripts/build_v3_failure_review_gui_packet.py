#!/usr/bin/env python3
"""
Build a targeted human-review packet for diagnosing the inactive v3 six-bag
over-permissive failure.

Selects 60-100 events from test/run_v3_inactive_sixbag_benchmark_20260420/
events.jsonl (authoritative v3 prob_reliable), stratified into 7 diagnostic
buckets, and writes:

  <out_dir>/
    REVIEW_GUIDE.md              (copied by the build from in-repo template)
    README_RUN_GUI.md            (copied from template)
    sheets/v3_failure_review_label_sheet.csv
    selected_events/review_candidates.csv
    selected_events/review_candidates.json
    overlays/<review_id>.png     (bbox + water-mask overlay on the nearest static frame)
    thumbnails/<review_id>.png   (128px square crop around the bbox for fast listing)
    gui_state/                   (empty; GUI writes progress/autosave here)
    analysis/README.md           (copied from template)
    packet_manifest.json

This script is READ-ONLY with respect to the benchmark run_dir and all active
configs. It never calls model / training / eval code.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import random
import shutil
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

TAU_CHAR = 0.825
TAU_V2_PACKAGED = 0.8823032379150391

WATERCRAFT_CLASSES = {
    "boat", "tugboat", "ship", "barge", "sailboat", "ferry yacht",
    "tugboat ferry", "vessel", "vessel tugboat", "vessel tugboat sailboat",
    "##boat sailboat", "barge tugboat ferry", "barge ferry yacht", "ferry", "yacht",
}
SCENE_CLUTTER_CLASSES = {
    "crane", "antenna crane", "tower", "mast", "mast antenna", "mast antenna crane",
    "lighthouse", "tower lighthouse", "building lighthouse", "building",
    "bridge", "pier bridge", "rope", "antenna",
}
DEGRADED_BAGS = {"night_bridge", "night_tanker", "dusk_party_glare"}


def _load_events(run_dir: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    p = run_dir / "raw" / "events.jsonl"
    with open(p, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            d["_evidx"] = i
            rows.append(d)
    return rows


def _load_aligned(aligned_path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(aligned_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _enrich_event(ev: Dict[str, Any]) -> Dict[str, Any]:
    ev = dict(ev)
    d = _load_aligned(ev.get("aligned_path", ""))
    bbox = (d.get("bbox") if d else None) or {}
    ctx = (d.get("context") if d else None) or {}
    al = (d.get("aligned") if d else None) or {}
    ev["proposal_class_name"] = bbox.get("class_name") or "unknown"
    ev["detector_score"] = bbox.get("score")
    ev["bbox_xyxy"] = bbox.get("xyxy")
    ev["context_ros_time_sec"] = ctx.get("timestamp_sec")
    ev["mask_path"] = (ctx.get("mask") or {}).get("path")
    ev["iou_water_mask_box"] = al.get("iou_water_mask_box")
    ev["water_frac_inside_box"] = al.get("water_frac_inside_box")
    ev["water_frac_in_expanded_roi"] = al.get("water_frac_in_expanded_roi")
    feat = al.get("feature_dict") or {}
    ev["feature_dict"] = feat
    return ev


def _is_watercraft(cls: str) -> bool:
    c = (cls or "").lower()
    if c in WATERCRAFT_CLASSES:
        return True
    return any(k in c for k in ("boat", "tug", "ship", "barge", "sail", "ferry", "yacht", "vessel"))


def _is_scene_clutter(cls: str) -> bool:
    c = (cls or "").lower()
    if c in SCENE_CLUTTER_CLASSES:
        return True
    return any(k in c for k in ("crane", "tower", "mast", "lighthouse", "bridge", "rope", "antenna", "building"))


def _stratify(events: List[Dict[str, Any]], quotas: Dict[str, int], seed: int) -> Tuple[List[Tuple[str, Dict[str, Any]]], Dict[str, int]]:
    rng = random.Random(seed)
    taken: List[Tuple[str, Dict[str, Any]]] = []
    used_idx = set()
    counts: Dict[str, int] = collections.defaultdict(int)

    def _pick(candidates: List[Dict[str, Any]], stratum: str, n: int, key_sort=None, reverse=False) -> None:
        pool = [e for e in candidates if e["_evidx"] not in used_idx]
        if key_sort is not None:
            pool.sort(key=key_sort, reverse=reverse)
        else:
            rng.shuffle(pool)
        for e in pool[: n]:
            taken.append((stratum, e))
            used_idx.add(e["_evidx"])
            counts[stratum] += 1

    # A. high_score_suspicious_scene_clutter
    A = [e for e in events if e["prob_reliable"] >= TAU_CHAR and _is_scene_clutter(e["proposal_class_name"])]
    _pick(A, "A_high_score_suspicious_scene_clutter", quotas["A"],
          key_sort=lambda e: -float(e["prob_reliable"]))

    # B. low_score_watercraft
    B = [e for e in events if e["prob_reliable"] < TAU_CHAR and _is_watercraft(e["proposal_class_name"])]
    _pick(B, "B_low_score_watercraft", quotas["B"],
          key_sort=lambda e: float(e["prob_reliable"]))

    # C. v3_accept_scene_vs_v2_reject (v3 accept @0.825, NOT above v2 packaged 0.8823) scene/clutter
    C = [e for e in events
         if e["prob_reliable"] >= TAU_CHAR
         and e["prob_reliable"] < TAU_V2_PACKAGED
         and _is_scene_clutter(e["proposal_class_name"])]
    _pick(C, "C_v3_accept_scene_vs_v2_reject", quotas["C"],
          key_sort=lambda e: -float(e["prob_reliable"]))

    # D. degraded_scene_cases: any event from degraded bags, prefer borderline (prob near 0.825)
    D = [e for e in events if e["bag_id"] in DEGRADED_BAGS]
    _pick(D, "D_degraded_scene_cases", quotas["D"],
          key_sort=lambda e: abs(float(e["prob_reliable"]) - TAU_CHAR))

    # E. detector_segmenter_disagreement: high prob but low water overlap, or vice versa
    def _disagree_score(e: Dict[str, Any]) -> float:
        iou = e.get("iou_water_mask_box") or 0.0
        wfb = e.get("water_frac_inside_box") or 0.0
        p = float(e["prob_reliable"])
        return p - max(iou, wfb)

    E = [e for e in events
         if (e.get("iou_water_mask_box") is not None)
         and ((e["prob_reliable"] >= TAU_CHAR and (e.get("iou_water_mask_box") or 0.0) < 0.10)
              or (e["prob_reliable"] < 0.5 and (e.get("water_frac_inside_box") or 0.0) > 0.3))]
    _pick(E, "E_detector_segmenter_disagreement", quotas["E"],
          key_sort=lambda e: -_disagree_score(e))

    # F. control_good_useful_cases: watercraft or person accepted @0.825
    F = [e for e in events
         if e["prob_reliable"] >= TAU_CHAR
         and (_is_watercraft(e["proposal_class_name"])
              or (e["proposal_class_name"] or "").lower() in {"person", "buoy"})]
    _pick(F, "F_control_good_useful_cases", quotas["F"],
          key_sort=lambda e: -float(e["prob_reliable"]))

    # G. control_bad_rejected_cases: low prob, not watercraft (plausible correct reject)
    G = [e for e in events
         if e["prob_reliable"] < 0.5
         and not _is_watercraft(e["proposal_class_name"])]
    _pick(G, "G_control_bad_rejected_cases", quotas["G"],
          key_sort=lambda e: float(e["prob_reliable"]))

    return taken, dict(counts)


def _load_frames_manifest(project_root: Path) -> Dict[str, List[Tuple[float, str]]]:
    """Return {bag_id: [(ros_time_sec, absolute_frame_path), ...]} sorted by ros_time_sec."""
    mp = project_root / "data" / "frames" / "manifest.jsonl"
    out: Dict[str, List[Tuple[float, str]]] = collections.defaultdict(list)
    if not mp.exists():
        return {}
    with open(mp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            bag = d.get("bag")
            t = float(d.get("ros_time_sec") or 0.0)
            fp = d.get("frame_path")
            if not (bag and fp):
                continue
            ap = (project_root / fp).resolve()
            out[bag].append((t, str(ap)))
    for bag in out:
        out[bag].sort(key=lambda kv: kv[0])
    return out


def _nearest_frame(frames: Dict[str, List[Tuple[float, str]]], bag: str, ts: Optional[float]) -> Tuple[Optional[str], Optional[float]]:
    if ts is None or bag not in frames or not frames[bag]:
        return None, None
    lst = frames[bag]
    best = min(lst, key=lambda kv: abs(kv[0] - ts))
    return best[1], abs(best[0] - ts)


def _parse_ts_from_frame_id(frame_id: str) -> Optional[float]:
    # live_<ros_time_sec>_<seq>
    if not frame_id or not frame_id.startswith("live_"):
        return None
    try:
        s = frame_id.split("_", 2)[1]
        return float(s)
    except Exception:
        return None


def _render_overlay(frame_path: str, mask_path: Optional[str], bbox_xyxy: Optional[List[float]],
                    out_path: Path, label_text: str) -> bool:
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore
    except Exception:
        return False
    try:
        im = Image.open(frame_path).convert("RGB")
    except Exception:
        return False
    W, H = im.size
    # Blend mask if present
    if mask_path and Path(mask_path).exists():
        try:
            m = Image.open(mask_path).convert("L").resize((W, H))
            blue = Image.new("RGB", (W, H), (40, 110, 200))
            alpha = m.point(lambda v: int(v * 0.45))  # water = brighter
            im = Image.composite(blue, im, alpha)
        except Exception:
            pass
    draw = ImageDraw.Draw(im)
    if bbox_xyxy and len(bbox_xyxy) == 4:
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        x1 = max(0, min(W - 1, x1)); x2 = max(0, min(W - 1, x2))
        y1 = max(0, min(H - 1, y1)); y2 = max(0, min(H - 1, y2))
        for off, col in ((2, (0, 0, 0)), (0, (255, 60, 0))):
            draw.rectangle([x1 - off, y1 - off, x2 + off, y2 + off], outline=col, width=3)
        try:
            draw.rectangle([x1, max(0, y1 - 20), x1 + 10 * max(8, len(label_text)), y1], fill=(255, 60, 0))
            draw.text((x1 + 3, max(0, y1 - 18)), label_text, fill=(255, 255, 255))
        except Exception:
            pass
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # downscale to <= 1280 wide to keep packet lightweight
    if im.width > 1280:
        new_h = int(im.height * 1280 / im.width)
        im = im.resize((1280, new_h))
    im.save(out_path, format="PNG", optimize=True)
    return True


def _render_thumbnail(frame_path: str, bbox_xyxy: Optional[List[float]], out_path: Path, size: int = 160) -> bool:
    try:
        from PIL import Image  # type: ignore
    except Exception:
        return False
    try:
        im = Image.open(frame_path).convert("RGB")
    except Exception:
        return False
    W, H = im.size
    if bbox_xyxy and len(bbox_xyxy) == 4:
        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
        cx = (x1 + x2) / 2.0; cy = (y1 + y2) / 2.0
        half = max(x2 - x1, y2 - y1) * 1.2
        half = max(half, 80.0)
        l = max(0, int(cx - half)); r = min(W, int(cx + half))
        t = max(0, int(cy - half)); b = min(H, int(cy + half))
        crop = im.crop((l, t, r, b))
    else:
        crop = im
    crop.thumbnail((size, size))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out_path, format="PNG", optimize=True)
    return True


REVIEW_GUIDE_MD = """# v3 failure review — REVIEW_GUIDE.md

This packet supports a **targeted diagnostic** review of the inactive v3
six-bag benchmark (`test/run_v3_inactive_sixbag_benchmark_20260420/`). v3 was
found to be **systemically over-permissive**: it accepts scene clutter
(rope, bridge, cranes, antennas, buildings, person) and rejects watercraft
(tugboat, sailboat, barge, ferry, ship). This review is meant to tell us
**what kind of fix v3 needs** — labels, features, class grouping, hard
negatives, or training objective.

## A. Main question for every event

> "Should this detection/context **increase confidence** in the USV camera
> perception system for navigation / trust?"

## B. Important clarification — this is NOT strict class-accuracy labeling

We are **not** evaluating detector classification accuracy. Don't obsess
over the exact class name. Judge:

- **usefulness** for USV trust,
- whether the **class label is good enough or misleading**,
- whether the **detection and segmentation support each other**,
- whether v3 is **accepting clutter** or **rejecting useful watercraft**.

A class name can be:
- technically correct (`class_correct`),
- off but semantically close for trust (`class_close_enough`),
- wrong, but the object/context is still useful for maritime trust (`class_wrong_but_context_useful`),
- wrong and **misleads** the trust decision (`class_wrong_and_misleading`),
- irrelevant (`class_not_important`), or
- unclear (`unsure_class`).

The main label (`reviewer_trust_label`) stays on trust usefulness. The
class-label field captures the class-name issue separately, so future v3/v4
work can decide whether detector class matters as a feature / grouping cue.

## C. Reviewer-trust-label definitions

- **useful_clear** — detection/context clearly helps USV perception trust;
  object/context is useful and visually understandable; segmentation/
  detection are good enough.
- **useful_degraded** — useful, but degraded by night/glare/reflection/blur/
  partial segmentation/bad box; should lower trust somewhat but is NOT a
  hard negative.
- **ambiguous** — plausible but uncertain; you can see why the system picked
  it, but it is not clearly useful.
- **not_useful** — irrelevant, misleading, clutter, bad detection, duplicate,
  or should **not** increase trust.

## D. Class-label assessment definitions

- **class_correct** — predicted class looks basically right.
- **class_close_enough** — exact class may be wrong but semantically close
  enough for trust/context.
- **class_wrong_but_context_useful** — class name is wrong, but the
  object/context is still useful for maritime trust.
- **class_wrong_and_misleading** — class name/detection is misleading and
  contributes to bad trust behavior (e.g. a rope labeled as a boat, a crane
  labeled as a useful obstacle).
- **class_not_important** — exact class doesn't matter here.
- **unsure_class** — can't tell.

## E. What to look for

**False-positive clues** (v3 accepting clutter):
- crane / tower / antenna / mast / lighthouse accepted as reliable.
- generic background (rope, building) accepted.
- duplicate / nested boxes on the same structure.
- boxes on irrelevant structure.
- high v3 score on visually unhelpful clutter.

**False-negative clues** (v3 rejecting useful watercraft):
- boat / tugboat / ship / buoy / sailboat with low v3 score but visually
  useful.
- useful shoreline / waterline context with low v3 score.
- degraded but still useful night/glare scene.

**Detector / segmenter disagreement**:
- good box but bad water mask,
- good mask but bad/wrong box,
- box near the waterline with low IoU that may still be expected geometry.

## F. Don't worry about

- exact numeric scores (`prob_reliable`),
- exact target_value / label_rule id,
- perfect object taxonomy,
- any equations or calibration math.

## G. What matters

- Useful? Degraded-but-useful? Unsure? Not useful? **Why?**
- Is the class label right / close / wrong-but-useful / wrong-and-misleading?
- Which issue tags apply?

## H. Safety

This review does NOT change any active config, active threshold, or active
checkpoint. v3 remains INACTIVE. Runtime τ remains the packaged v2 value
(~0.8823). The user's premade real-world / image-level perturbation script
is reserved for LATER robustness testing, after v3 is fixed / calibrated
and passes a clean inactive bag evaluation.
"""

README_RUN_GUI_MD = """# README — running the v3 failure review GUI

## Prerequisites

- Python 3 with Tkinter (standard library on most Linux setups).
- Optional: Pillow (`pip install pillow`) for image display. Without Pillow,
  the GUI still loads metadata + labels and validates paths; image display
  falls back to a placeholder (useful for remote smoke tests).

## Run

```bash
python3 scripts/review_v3_failure_gui.py \\
  --packet test/run_v3_inactive_sixbag_benchmark_20260420/manual_v3_failure_review_gui_packet
```

## Smoke test (no interactive display)

```bash
python3 scripts/review_v3_failure_gui.py \\
  --packet test/run_v3_inactive_sixbag_benchmark_20260420/manual_v3_failure_review_gui_packet \\
  --smoke
```

The smoke mode loads the packet, validates CSV + candidate JSON + every
overlay path, checks the autosave directory is writable, prints a short
summary, and exits 0 without opening a window.

## Keyboard shortcuts (in GUI mode)

- `1` useful_clear
- `2` useful_degraded
- `3` ambiguous
- `4` not_useful
- `q` class_correct
- `w` class_close_enough
- `e` class_wrong_but_context_useful
- `r` class_wrong_and_misleading
- `s` Save
- Ctrl+`s` Save and Next
- `n` Next
- `b` Previous

## Output files

- `sheets/v3_failure_review_label_sheet.csv` — canonical label sheet (one row
  per `review_id`). Partially-filled rows are fine; the GUI resumes in place.
- `gui_state/progress.json` — {"current_index": int, "updated_utc": "..."}.
- `gui_state/labels_autosave.jsonl` — append-only autosave log of every save.
- `gui_state/backup/` — rotating CSV backups on each save.

## Safety

The GUI does not call any model / training / eval code. It only reads
images from the packet folder and writes labels under `sheets/` and
`gui_state/`. It never writes to `configs/`, `data/labels/`, or to any
active runtime file.
"""

ANALYSIS_README_MD = """# analysis/ — placeholder

Once you have (even partially) filled in
`../sheets/v3_failure_review_label_sheet.csv` via the GUI, you can run:

```bash
python3 scripts/analyze_v3_failure_review_labels.py \\
  --packet test/run_v3_inactive_sixbag_benchmark_20260420/manual_v3_failure_review_gui_packet
```

…which will summarize labels by **stratum** (A..G), **proposal class**,
**bag**, and **issue tag**, and will produce CSVs here recording:

- likely false-positive clutter events (v3-accepted + `reviewer_trust_label ∈
  {not_useful, ambiguous}`);
- likely false-negative useful watercraft (`prob_reliable < 0.825` +
  `reviewer_trust_label ∈ {useful_clear, useful_degraded}`);
- `class_wrong_and_misleading` counts by class;
- issue-tag histograms (`likely_label_rule_problem`,
  `likely_feature_problem`, `likely_training_problem`, …).

**Do not** run this analyzer before any labels are written; its `--smoke`
mode exists only to validate the packet / CSV schema without writing.
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default="test/run_v3_inactive_sixbag_benchmark_20260420")
    ap.add_argument("--out-dir", default="test/run_v3_inactive_sixbag_benchmark_20260420/manual_v3_failure_review_gui_packet")
    ap.add_argument("--max-examples", type=int, default=80)
    ap.add_argument("--seed", type=int, default=20260420)
    ap.add_argument("--no-thumbnails", action="store_true")
    args = ap.parse_args()

    run_dir = (PROJECT_ROOT / args.run_dir).resolve() if not os.path.isabs(args.run_dir) else Path(args.run_dir).resolve()
    out_dir = (PROJECT_ROOT / args.out_dir).resolve() if not os.path.isabs(args.out_dir) else Path(args.out_dir).resolve()

    events_raw = _load_events(run_dir)
    if not events_raw:
        print(f"[build] no events under {run_dir}/raw/events.jsonl", file=sys.stderr)
        sys.exit(1)
    events = [_enrich_event(e) for e in events_raw]

    # Quotas — roughly matching the task spec. Scaled against --max-examples
    base_quotas = {"A": 28, "B": 18, "C": 12, "D": 12, "E": 12, "F": 8, "G": 8}
    total_base = sum(base_quotas.values())  # 98
    if args.max_examples != total_base:
        scale = args.max_examples / float(total_base)
        quotas = {k: max(1, int(round(v * scale))) for k, v in base_quotas.items()}
    else:
        quotas = dict(base_quotas)

    taken, strata_counts = _stratify(events, quotas, args.seed)
    # Backfill from remaining events if we undershot max_examples significantly
    used = {e["_evidx"] for _, e in taken}
    shortfall = args.max_examples - len(taken)
    if shortfall > 0:
        pool = [e for e in events if e["_evidx"] not in used]
        pool.sort(key=lambda e: abs(float(e["prob_reliable"]) - TAU_CHAR))
        for e in pool[: shortfall]:
            taken.append(("Z_backfill_borderline", e))
            strata_counts["Z_backfill_borderline"] = strata_counts.get("Z_backfill_borderline", 0) + 1

    # Prepare output tree
    (out_dir / "overlays").mkdir(parents=True, exist_ok=True)
    (out_dir / "thumbnails").mkdir(parents=True, exist_ok=True)
    (out_dir / "sheets").mkdir(parents=True, exist_ok=True)
    (out_dir / "selected_events").mkdir(parents=True, exist_ok=True)
    (out_dir / "gui_state").mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis").mkdir(parents=True, exist_ok=True)

    frames_idx = _load_frames_manifest(PROJECT_ROOT)

    # Write templates
    (out_dir / "REVIEW_GUIDE.md").write_text(REVIEW_GUIDE_MD, encoding="utf-8")
    (out_dir / "README_RUN_GUI.md").write_text(README_RUN_GUI_MD, encoding="utf-8")
    (out_dir / "analysis" / "README.md").write_text(ANALYSIS_README_MD, encoding="utf-8")

    # Assemble candidate rows
    cand_rows: List[Dict[str, Any]] = []
    missing_overlays: List[str] = []
    missing_thumbs: List[str] = []
    for i, (stratum, ev) in enumerate(taken):
        review_id = f"R{i:03d}_{stratum[:2]}"
        fid = ev.get("frame_id") or ""
        ts = _parse_ts_from_frame_id(fid) or ev.get("context_ros_time_sec")
        fpath, dt = _nearest_frame(frames_idx, ev["bag_id"], ts)
        overlay_rel = f"overlays/{review_id}.png"
        thumb_rel = f"thumbnails/{review_id}.png"
        label = f"{ev['proposal_class_name']} p={ev['prob_reliable']:.3f}"
        ok_ov = False
        if fpath:
            ok_ov = _render_overlay(fpath, ev.get("mask_path"), ev.get("bbox_xyxy"),
                                     out_dir / overlay_rel, label)
        if not ok_ov:
            missing_overlays.append(review_id)
        ok_th = False
        if fpath and not args.no_thumbnails:
            ok_th = _render_thumbnail(fpath, ev.get("bbox_xyxy"), out_dir / thumb_rel)
        if not ok_th:
            missing_thumbs.append(review_id)

        cand_rows.append({
            "review_id": review_id,
            "stratum": stratum,
            "bag_id": ev["bag_id"],
            "frame_id": fid,
            "aligned_path": ev.get("aligned_path"),
            "mask_path": ev.get("mask_path"),
            "source_frame_path_used": fpath,
            "source_frame_time_delta_sec": dt,
            "proposal_class_name": ev["proposal_class_name"],
            "prob_reliable": float(ev["prob_reliable"]),
            "v3_accept_at_0p825": bool(float(ev["prob_reliable"]) >= TAU_CHAR),
            "v3_above_v2_packaged_0p8823": bool(float(ev["prob_reliable"]) >= TAU_V2_PACKAGED),
            "detector_score": ev.get("detector_score"),
            "bbox_xyxy": ev.get("bbox_xyxy"),
            "iou_water_mask_box": ev.get("iou_water_mask_box"),
            "water_frac_inside_box": ev.get("water_frac_inside_box"),
            "water_frac_in_expanded_roi": ev.get("water_frac_in_expanded_roi"),
            "overlay_path": overlay_rel if ok_ov else None,
            "thumbnail_path": thumb_rel if ok_th else None,
            "inactive_threshold": TAU_CHAR,
            "v2_packaged_threshold_reference": TAU_V2_PACKAGED,
            "v2_reference_note": "collector caveat: events.decision_threshold/run_id are active v2 values; prob_reliable here is v3.",
        })

    # Sanity: no duplicate review_ids
    rids = [r["review_id"] for r in cand_rows]
    assert len(set(rids)) == len(rids), "duplicate review_ids generated"

    # Write candidate files
    with open(out_dir / "selected_events" / "review_candidates.json", "w", encoding="utf-8") as f:
        json.dump({
            "schema_version": "v3_failure_review_candidates_v1",
            "run_dir_source": str(run_dir),
            "inactive_threshold": TAU_CHAR,
            "v2_packaged_threshold_reference": TAU_V2_PACKAGED,
            "total_candidates": len(cand_rows),
            "strata_counts": strata_counts,
            "candidates": cand_rows,
        }, f, indent=2)

    # Candidates CSV (a flat copy for quick inspection)
    flat_fields = [
        "review_id", "stratum", "bag_id", "frame_id", "proposal_class_name",
        "prob_reliable", "v3_accept_at_0p825", "v3_above_v2_packaged_0p8823",
        "detector_score", "iou_water_mask_box", "water_frac_inside_box",
        "water_frac_in_expanded_roi", "aligned_path", "overlay_path",
        "thumbnail_path", "source_frame_path_used", "source_frame_time_delta_sec",
    ]
    with open(out_dir / "selected_events" / "review_candidates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=flat_fields)
        w.writeheader()
        for r in cand_rows:
            w.writerow({k: r.get(k) for k in flat_fields})

    # Label sheet (blank review fields). GUI resumes in-place.
    label_fields = flat_fields + [
        "reviewer_trust_label",
        "class_label_assessment",
        "detection_quality",
        "segmentation_quality",
        "context_usefulness",
        "issue_tags",          # semicolon-separated
        "confidence",          # 1..5
        "reviewer_notes",
        "last_updated",
    ]
    sheet_path = out_dir / "sheets" / "v3_failure_review_label_sheet.csv"
    if not sheet_path.exists():
        with open(sheet_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=label_fields)
            w.writeheader()
            for r in cand_rows:
                row = {k: r.get(k) for k in flat_fields}
                for k in label_fields[len(flat_fields):]:
                    row[k] = ""
                w.writerow(row)
    else:
        # Merge: keep existing filled labels; append new review_ids if any.
        existing: Dict[str, Dict[str, str]] = {}
        with open(sheet_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                existing[row["review_id"]] = row
        with open(sheet_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=label_fields)
            w.writeheader()
            for r in cand_rows:
                base = {k: r.get(k) for k in flat_fields}
                for k in label_fields[len(flat_fields):]:
                    base[k] = ""
                prior = existing.get(r["review_id"])
                if prior:
                    for k in label_fields[len(flat_fields):]:
                        if prior.get(k, ""):
                            base[k] = prior[k]
                w.writerow(base)

    manifest = {
        "schema_version": "v3_failure_review_packet_v1",
        "out_dir": str(out_dir),
        "run_dir_source": str(run_dir),
        "total_candidates": len(cand_rows),
        "strata_counts": strata_counts,
        "quotas": quotas,
        "seed": args.seed,
        "inactive_threshold": TAU_CHAR,
        "v2_packaged_threshold_reference": TAU_V2_PACKAGED,
        "missing_overlay_review_ids": missing_overlays,
        "missing_thumbnail_review_ids": missing_thumbs,
        "label_sheet_path": str(sheet_path.relative_to(out_dir)),
        "candidate_json_path": "selected_events/review_candidates.json",
        "candidate_csv_path": "selected_events/review_candidates.csv",
        "notes": [
            "This packet targets the diagnostic failure cases of inactive v3 on the six-bag benchmark.",
            "Strata A/B/C/D/E/F/G described in REVIEW_GUIDE.md.",
            "Overlays are lightweight PIL renders of nearest static frames from data/frames/<bag>/ with bbox + water-mask tint. They are diagnostic, not a full DINO re-inference overlay.",
        ],
    }
    with open(out_dir / "packet_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(json.dumps({
        "total_candidates": len(cand_rows),
        "strata_counts": strata_counts,
        "missing_overlays": len(missing_overlays),
        "missing_thumbnails": len(missing_thumbs),
        "label_sheet": str(sheet_path),
    }, indent=2))


if __name__ == "__main__":
    main()
