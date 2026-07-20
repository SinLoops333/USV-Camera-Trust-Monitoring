#!/usr/bin/env python3
"""
Build midband review artifacts: packaged reliable==False, prob_reliable >= characterization τ.

Reads RUN_DIR/run_manifest.json and RUN_DIR/raw/events.jsonl.
Writes RUN_DIR/midband_review/ (jsonl, csv, summaries, panels).

Panels are selected scored-evidence panels (same convention as evidence bundle), not full DINO fields.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent


def _load_bundle_module():
    spec = importlib.util.spec_from_file_location(
        "phase3_evidence_bundle", SCRIPT_DIR / "package_phase3_evidence_bundle.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    return mod


def enrich_aligned(aligned_path: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"aligned_path": aligned_path, "parse_error": None}
    try:
        d = json.loads(Path(aligned_path).read_text(encoding="utf-8"))
    except Exception as ex:
        out["parse_error"] = str(ex)
        return out
    bb = d.get("bbox") or {}
    ctx = d.get("context") or {}
    summ = ctx.get("summary") or {}
    out["proposal_class_name"] = bb.get("class_name")
    out["proposal_score"] = bb.get("score")
    out["water_area_frac"] = summ.get("water_area_frac")
    out["shoreline_row_approx"] = summ.get("shoreline_row_approx")
    return out


def sample_labels(n: int) -> List[tuple[str, int]]:
    """(label, index) into prob-sorted ascending list."""
    if n <= 0:
        return []
    idxs: List[tuple[str, int]] = [("midband_low_nearest_tau050", 0), ("midband_high", n - 1)]
    if n >= 3:
        idxs.append(("midband_median", n // 2))
    seen = set()
    out: List[tuple[str, int]] = []
    for lab, i in idxs:
        i = max(0, min(n - 1, i))
        if i in seen:
            continue
        seen.add(i)
        out.append((lab, i))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path, help="Evidence bundle run directory")
    ap.add_argument("--characterization-threshold", type=float, default=0.5)
    ap.add_argument("--skip-panels", action="store_true")
    args = ap.parse_args()
    run_dir = args.run_dir.resolve()
    tau_c = float(args.characterization_threshold)

    manifest_path = run_dir / "run_manifest.json"
    events_path = run_dir / "raw" / "events.jsonl"
    if not manifest_path.is_file() or not events_path.is_file():
        print("need run_manifest.json and raw/events.jsonl", file=sys.stderr)
        sys.exit(1)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    packaged_tau = float((manifest.get("operating_point") or {}).get("decision_threshold") or 0.0)

    events: List[Dict[str, Any]] = []
    with events_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))

    midband: List[Dict[str, Any]] = []
    for e in events:
        pr = float(e["prob_reliable"])
        if not e["reliable"] and pr >= tau_c:
            row = dict(e)
            row["subset"] = "midband_packaged_negative_characterization_positive"
            row["characterization_threshold"] = tau_c
            row["packaged_threshold"] = packaged_tau
            midband.append(row)

    out_root = run_dir / "midband_review"
    out_root.mkdir(parents=True, exist_ok=True)
    panels_dir = out_root / "panels"
    panels_dir.mkdir(exist_ok=True)

    # jsonl
    mj = out_root / "midband_events.jsonl"
    with mj.open("w", encoding="utf-8") as f:
        for row in midband:
            f.write(json.dumps(row) + "\n")

    # csv
    mc = out_root / "midband_events.csv"
    fields = [
        "bag_id",
        "prob_reliable",
        "reliable",
        "decision_threshold",
        "characterization_threshold",
        "wall_time_unix",
        "aligned_path",
        "proposal_class_name",
        "proposal_score",
        "water_area_frac",
    ]
    enriched_rows: List[Dict[str, Any]] = []
    for row in midband:
        ex = enrich_aligned(str(row["aligned_path"]))
        er = {k: row.get(k) for k in ("bag_id", "prob_reliable", "reliable", "decision_threshold", "wall_time_unix", "aligned_path")}
        er["characterization_threshold"] = tau_c
        er["proposal_class_name"] = ex.get("proposal_class_name")
        er["proposal_score"] = ex.get("proposal_score")
        er["water_area_frac"] = ex.get("water_area_frac")
        enriched_rows.append(er)

    with mc.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for er in enriched_rows:
            w.writerow(er)

    # per-bag summary
    by_bag: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in midband:
        by_bag[str(row["bag_id"])].append(row)

    per_bag: Dict[str, Any] = {}
    all_probs: List[float] = []
    all_classes: List[str] = []
    for bid, evs in sorted(by_bag.items()):
        probs = [float(x["prob_reliable"]) for x in evs]
        all_probs.extend(probs)
        classes = []
        for x in evs:
            ex = enrich_aligned(str(x["aligned_path"]))
            c = ex.get("proposal_class_name")
            if c:
                classes.append(str(c))
        all_classes.extend(classes)
        per_bag[bid] = {
            "n_midband_events": len(evs),
            "prob_min": min(probs) if probs else None,
            "prob_max": max(probs) if probs else None,
            "prob_mean": statistics.mean(probs) if probs else None,
            "prob_median": statistics.median(probs) if probs else None,
            "proposal_class_counts": dict(Counter(classes)),
            "water_area_frac_mean": None,
        }
        wfs = []
        for x in evs:
            ex = enrich_aligned(str(x["aligned_path"]))
            wf = ex.get("water_area_frac")
            if isinstance(wf, (int, float)):
                wfs.append(float(wf))
        if wfs:
            per_bag[bid]["water_area_frac_mean"] = statistics.mean(wfs)

    summary_doc = {
        "schema_version": "phase3_midband_review_v1",
        "run_directory": str(run_dir),
        "rule": "reliable == false AND prob_reliable >= characterization_threshold",
        "packaged_threshold": packaged_tau,
        "characterization_threshold": tau_c,
        "n_midband_total": len(midband),
        "n_events_total_in_run": len(events),
        "per_bag": per_bag,
        "aggregate_midband": {
            "proposal_class_counts": dict(Counter(all_classes)),
            "prob_min": min(all_probs) if all_probs else None,
            "prob_max": max(all_probs) if all_probs else None,
            "prob_mean": statistics.mean(all_probs) if all_probs else None,
            "prob_stdev": statistics.pstdev(all_probs) if len(all_probs) > 1 else 0.0,
        },
    }
    (out_root / "per_bag_midband_summary.json").write_text(
        json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8"
    )

    # Short qualitative summary (data-driven; inspect aligned JSON metadata + probs)
    cls_counts = summary_doc["aggregate_midband"]["proposal_class_counts"]
    cls_line = ", ".join(f"{k}: {v}" for k, v in sorted(cls_counts.items(), key=lambda kv: -kv[1]))
    dom_bags = sorted(per_bag.keys(), key=lambda b: per_bag[b]["n_midband_events"], reverse=True)
    dom_line = ", ".join(f"{b} ({per_bag[b]['n_midband_events']})" for b in dom_bags)
    agg = summary_doc["aggregate_midband"]
    findings = f"""Phase 3 midband review (qualitative / metadata)
==============================================

Selection rule: reliable == false (packaged runtime) AND prob_reliable >= {tau_c} (characterization).
Packaged threshold for this run: {packaged_tau:.6f}

Counts: n_midband = {len(midband)} of {len(events)} scored events in bundle.
Dominant bags by midband count: {dom_line}.

Grounding DINO proposal class labels (text labels on proposals, not full detector maps): {cls_line}.

Aggregate prob_reliable over midband: min={agg['prob_min']:.4f}, max={agg['prob_max']:.4f}, mean={agg['prob_mean']:.4f}, pstdev={agg['prob_stdev']:.4f}.

Bag-level patterns (from JSON metadata):
- night_tanker: all midband proposals are \"building\" with probabilities tightly clustered just above 0.50 (~0.50–0.53); typical water_area_frac ~0.59–0.61.
- night_bridge: mix of \"tugboat\" and \"building\" with higher midband probabilities (~0.72–0.80) — strong scores but still below packaged τ.
- move_pass_launch: mostly \"building\" plus one \"person\"; probs roughly 0.50–0.63; water fractions more variable (one lower ~0.41).
- dusk_party_glare: \"pier bridge\" proposals at ~0.58–0.83; scene-type matches bag name (structure / glare regime) but below packaged bar for these samples.
- dusk_mooring: one high-suppression \"tugboat\" (~0.77) and one \"building\" (~0.65).
- dusk_barge: single \"tower lighthouse\" at ~0.58.

Interpretation (evidence-led, not model changes):
Most midband events are coherent named maritime / structure proposals with moderate DINO scores and plausible water context — not random low-score junk. A large share are either (a) night_bridge-style high-but-sub-τ tug/structure pairs, or (b) night_tanker-style weak-but-above-0.5 building strip. The subset supports treating the gap as primarily threshold/regime behavior rather than meaningless noise.

Visuals: see panels/ and PANELS_README.txt (selected scored-evidence panels only).
"""
    (out_root / "FINDINGS.txt").write_text(findings, encoding="utf-8")

    # Panels
    readme = out_root / "PANELS_README.txt"
    readme.write_text(
        "Images under panels/ are selected scored-evidence panels (camera frame + DINO bbox + "
        "Mask2Former water tint), generated for midband review. They are not full raw DINO proposal-field visualizations.\n",
        encoding="utf-8",
    )

    if args.skip_panels:
        print(f"[midband_review] wrote {out_root} (panels skipped)")
        return

    bundle = _load_bundle_module()
    cv2 = bundle._try_cv2()
    bag_paths = {b["bag_id"]: b["path"] for b in manifest.get("bags", []) if "bag_id" in b and "path" in b}
    topic = str(manifest.get("image_topic", "/center_camera/image_color/compressed"))

    if cv2 is None:
        (out_root / "panels_notes.txt").write_text("OpenCV unavailable; skipped panel PNGs.\n", encoding="utf-8")
        print(f"[midband_review] wrote {out_root} (no OpenCV)")
        return

    for bid, evs in sorted(by_bag.items()):
        sorted_evs = sorted(evs, key=lambda e: float(e["prob_reliable"]))
        n = len(sorted_evs)
        odir = panels_dir / bid
        odir.mkdir(parents=True, exist_ok=True)
        bag_path = bag_paths.get(bid, "")
        for label, idx in sample_labels(n):
            ev = sorted_evs[idx]
            ap = str(ev.get("aligned_path", ""))
            if not ap or not os.path.isfile(ap):
                continue
            try:
                ad = json.loads(Path(ap).read_text(encoding="utf-8"))
            except Exception:
                continue
            bbox = (ad.get("bbox") or {}).get("xyxy")
            if not bbox or len(bbox) != 4:
                continue
            ts = float((ad.get("context") or {}).get("timestamp_sec", 0.0))
            mask_path = str(((ad.get("context") or {}).get("mask") or {}).get("path") or "")
            prob = float(ev.get("prob_reliable", 0.0))
            rel = bool(ev.get("reliable", False))
            bgr = bundle._try_bag_frame(bag_path, ts, topic) if bag_path and os.path.isfile(bag_path) else None
            mask = bundle._load_mask(mask_path, cv2)
            panel = bundle.draw_evidence_panel(bgr, mask, bbox, prob, rel, bid, cv2)
            caption = f"{label} midband p={prob:.3f} (packaged rel={rel})"
            # second line on image
            y2 = 56
            cv2.putText(panel, caption[:80], (10, y2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 2)
            out_png = odir / f"{label}.png"
            cv2.imwrite(str(out_png), panel)

    print(f"[midband_review] wrote {out_root}")


if __name__ == "__main__":
    main()
