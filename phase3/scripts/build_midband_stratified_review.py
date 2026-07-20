#!/usr/bin/env python3
"""
Stratify suppressed midband: low [τ_char, 0.65) vs high [0.65, τ_packaged).

Requires RUN_DIR/run_manifest.json and RUN_DIR/raw/events.jsonl.
Writes RUN_DIR/midband_stratified_review/.

Panels = selected scored-evidence panels (not full DINO proposal fields).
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
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent

LOW_CUT = 0.65  # low-midband: [tau_char, LOW_CUT), high-midband: [LOW_CUT, tau_packaged)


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
    return out


def assign_stratum(
    p: float, tau_char: float, tau_packaged: float
) -> Optional[str]:
    """Return 'low_midband' | 'high_midband' | None (outside suppressed midband)."""
    if p < tau_char or p >= tau_packaged:
        return None
    if p < LOW_CUT:
        return "low_midband"
    return "high_midband"


def stratum_samples(sorted_evs: List[Dict[str, Any]], stratum: str) -> List[Tuple[str, int]]:
    """Up to min/max prob index in sorted_evs (sorted ascending by p)."""
    n = len(sorted_evs)
    if n == 0:
        return []
    if n == 1:
        return [(f"{stratum}_only", 0)]
    return [
        (f"{stratum}_min_p", 0),
        (f"{stratum}_max_p", n - 1),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--characterization-threshold", type=float, default=0.5)
    ap.add_argument("--skip-panels", action="store_true")
    ap.add_argument("--skip-plots", action="store_true")
    args = ap.parse_args()
    run_dir = args.run_dir.resolve()
    tau_c = float(args.characterization_threshold)

    manifest_path = run_dir / "run_manifest.json"
    events_path = run_dir / "raw" / "events.jsonl"
    if not manifest_path.is_file() or not events_path.is_file():
        print("need run_manifest.json and raw/events.jsonl", file=sys.stderr)
        sys.exit(1)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tau_pkg = float((manifest.get("operating_point") or {}).get("decision_threshold") or 0.0)

    events: List[Dict[str, Any]] = []
    with events_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))

    low_rows: List[Dict[str, Any]] = []
    high_rows: List[Dict[str, Any]] = []
    for e in events:
        if e["reliable"]:
            continue
        pr = float(e["prob_reliable"])
        st = assign_stratum(pr, tau_c, tau_pkg)
        if st is None:
            continue
        row = dict(e)
        row["midband_stratum"] = st
        row["stratification_cuts"] = {
            "characterization_threshold": tau_c,
            "low_high_cut": LOW_CUT,
            "packaged_threshold_exclusive_upper": tau_pkg,
            "conventions": [
                f"low_midband: {tau_c} <= p < {LOW_CUT}",
                f"high_midband: {LOW_CUT} <= p < {tau_pkg}",
                f"p == {LOW_CUT} counts as high_midband",
            ],
        }
        if st == "low_midband":
            low_rows.append(row)
        else:
            high_rows.append(row)

    out_root = run_dir / "midband_stratified_review"
    out_root.mkdir(parents=True, exist_ok=True)
    plots_dir = out_root / "plots"
    plots_dir.mkdir(exist_ok=True)
    panels_root = out_root / "panels"

    def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    write_jsonl(out_root / "low_midband_events.jsonl", low_rows)
    write_jsonl(out_root / "high_midband_events.jsonl", high_rows)

    csv_fields = [
        "bag_id",
        "midband_stratum",
        "prob_reliable",
        "reliable",
        "decision_threshold",
        "wall_time_unix",
        "aligned_path",
        "proposal_class_name",
        "proposal_score",
        "water_area_frac",
    ]

    def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                ex = enrich_aligned(str(r["aligned_path"]))
                er = {k: r.get(k) for k in csv_fields if k in r}
                er["proposal_class_name"] = ex.get("proposal_class_name")
                er["proposal_score"] = ex.get("proposal_score")
                er["water_area_frac"] = ex.get("water_area_frac")
                w.writerow(er)

    write_csv(out_root / "low_midband_events.csv", low_rows)
    write_csv(out_root / "high_midband_events.csv", high_rows)

    by_bag_low: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_bag_high: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in low_rows:
        by_bag_low[str(r["bag_id"])].append(r)
    for r in high_rows:
        by_bag_high[str(r["bag_id"])].append(r)
    all_bags = sorted(set(by_bag_low.keys()) | set(by_bag_high.keys()))

    def bag_stats(evs: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not evs:
            return {
                "n": 0,
                "prob_min": None,
                "prob_max": None,
                "prob_mean": None,
                "prob_median": None,
                "proposal_class_counts": {},
                "water_area_frac_mean": None,
            }
        probs = [float(x["prob_reliable"]) for x in evs]
        classes = []
        wfs = []
        for x in evs:
            ex = enrich_aligned(str(x["aligned_path"]))
            c = ex.get("proposal_class_name")
            if c:
                classes.append(str(c))
            wf = ex.get("water_area_frac")
            if isinstance(wf, (int, float)):
                wfs.append(float(wf))
        return {
            "n": len(evs),
            "prob_min": min(probs),
            "prob_max": max(probs),
            "prob_mean": statistics.mean(probs),
            "prob_median": statistics.median(probs),
            "proposal_class_counts": dict(Counter(classes)),
            "water_area_frac_mean": statistics.mean(wfs) if wfs else None,
        }

    per_bag: Dict[str, Any] = {}
    for bid in all_bags:
        per_bag[bid] = {
            "low_midband": bag_stats(by_bag_low.get(bid, [])),
            "high_midband": bag_stats(by_bag_high.get(bid, [])),
        }

    summary_doc = {
        "schema_version": "phase3_midband_stratified_v1",
        "run_directory": str(run_dir),
        "characterization_threshold": tau_c,
        "packaged_threshold": tau_pkg,
        "low_high_probability_cut": LOW_CUT,
        "n_low_midband": len(low_rows),
        "n_high_midband": len(high_rows),
        "n_midband_total": len(low_rows) + len(high_rows),
        "per_bag": per_bag,
    }
    (out_root / "per_bag_midband_strata_summary.json").write_text(
        json.dumps(summary_doc, indent=2) + "\n", encoding="utf-8"
    )

    # Plots
    if not args.skip_plots:
        bag_ids = sorted(set(b["bag_id"] for b in low_rows + high_rows))
        nl = [per_bag[b]["low_midband"]["n"] for b in bag_ids]
        nh = [per_bag[b]["high_midband"]["n"] for b in bag_ids]
        x = np.arange(len(bag_ids))
        w = 0.35
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(x - w / 2, nl, width=w, label=f"low-midband [{tau_c}, {LOW_CUT})", color="coral")
        ax.bar(x + w / 2, nh, width=w, label=f"high-midband [{LOW_CUT}, τ_pkg)", color="steelblue")
        ax.set_xticks(x)
        ax.set_xticklabels(bag_ids, rotation=30, ha="right")
        ax.set_ylabel("event count")
        ax.set_title("Stratified suppressed midband: counts by bag")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(plots_dir / "strata_counts_by_bag.png", dpi=120)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(9, 4))
        tot = np.array([max(1, nl[i] + nh[i]) for i in range(len(bag_ids))])
        fl = np.array(nl, dtype=float) / tot
        fh = np.array(nh, dtype=float) / tot
        ax.bar(x, fl, width=0.55, label="fraction low-midband", color="coral")
        ax.bar(x, fh, width=0.55, bottom=fl, label="fraction high-midband", color="steelblue")
        ax.set_xticks(x)
        ax.set_xticklabels(bag_ids, rotation=30, ha="right")
        ax.set_ylabel("fraction of stratum events in bag")
        ax.set_ylim(0, 1.05)
        ax.legend(loc="upper right", fontsize=8)
        ax.set_title("Within-bag split of midband mass (low vs high stratum)")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(plots_dir / "strata_fraction_stacked_by_bag.png", dpi=120)
        plt.close(fig)

        mls = [per_bag[b]["low_midband"]["prob_mean"] or 0.0 for b in bag_ids]
        mhs = [per_bag[b]["high_midband"]["prob_mean"] or 0.0 for b in bag_ids]
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.bar(x - w / 2, mls, width=w, label="mean p (low-midband)", color="coral")
        ax.bar(x + w / 2, mhs, width=w, label="mean p (high-midband)", color="steelblue")
        ax.set_xticks(x)
        ax.set_xticklabels(bag_ids, rotation=30, ha="right")
        ax.set_ylabel("mean prob_reliable")
        ax.set_title("Mean probability by stratum and bag (empty stratum → 0)")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(plots_dir / "strata_mean_prob_by_bag.png", dpi=120)
        plt.close(fig)

    # Panels
    (out_root / "PANELS_README.txt").write_text(
        "Panels are selected scored-evidence panels (camera + DINO bbox + Mask2Former water tint), "
        "not full raw DINO proposal-field visualizations.\n",
        encoding="utf-8",
    )

    if not args.skip_panels:
        bundle = _load_bundle_module()
        cv2 = bundle._try_cv2()
        bag_paths = {b["bag_id"]: b["path"] for b in manifest.get("bags", []) if "bag_id" in b and "path" in b}
        topic = str(manifest.get("image_topic", "/center_camera/image_color/compressed"))
        if cv2 is None:
            (out_root / "panels_notes.txt").write_text("OpenCV unavailable; skipped panels.\n", encoding="utf-8")
        else:
            for bid in all_bags:
                for stratum_name, bucket, prefix in (
                    ("low_midband", by_bag_low.get(bid, []), "low"),
                    ("high_midband", by_bag_high.get(bid, []), "high"),
                ):
                    if not bucket:
                        continue
                    sorted_evs = sorted(bucket, key=lambda e: float(e["prob_reliable"]))
                    odir = panels_root / bid / prefix
                    odir.mkdir(parents=True, exist_ok=True)
                    bag_path = bag_paths.get(bid, "")
                    for label, idx in stratum_samples(sorted_evs, prefix):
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
                        cap = f"{label} {stratum_name} p={prob:.3f}"
                        cv2.putText(panel, cap[:90], (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 200), 2)
                        cv2.imwrite(str(odir / f"{label}.png"), panel)

    # FINDINGS
    dom_low = sorted(all_bags, key=lambda b: per_bag[b]["low_midband"]["n"], reverse=True)
    dom_high = sorted(all_bags, key=lambda b: per_bag[b]["high_midband"]["n"], reverse=True)
    findings = f"""Stratified suppressed midband review
================================

Cuts (unchanged runtime τ_pkg = {tau_pkg:.6f}):
  low-midband:  {tau_c} <= p < {LOW_CUT}
  high-midband: {LOW_CUT} <= p < τ_pkg
  Convention: p == {LOW_CUT} is high-midband.

Only events with reliable==false and p in [τ_char, τ_pkg) are stratified (suppressed midband).

Counts: low_midband n={len(low_rows)}, high_midband n={len(high_rows)}, total midband n={len(low_rows) + len(high_rows)}.

Bags ranked by low-midband n: {", ".join(f"{b}({per_bag[b]['low_midband']['n']})" for b in dom_low)}.
Bags ranked by high-midband n: {", ".join(f"{b}({per_bag[b]['high_midband']['n']})" for b in dom_high)}.

See per_bag_midband_strata_summary.json for class counts and water_area_frac means.
Plots: plots/strata_*.png. Panels: panels/<bag>/low|high/ (selected scored-evidence only).
"""
    (out_root / "FINDINGS.txt").write_text(findings, encoding="utf-8")
    print(f"[midband_stratified] wrote {out_root}")


if __name__ == "__main__":
    main()
