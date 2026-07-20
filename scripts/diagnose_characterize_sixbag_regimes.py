#!/usr/bin/env python3
"""Regime diagnosis for a six-bag characterize run: strata, classes, cleanup, aligned geometry.

Reads combined raw/events.jsonl and per-event aligned JSON paths.
Does not modify models or configs.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TAU_DEFAULT = 0.8823032379150391
LOW_CUT = 0.65
CHAR_CUT = 0.5

BAGS = [
    "dusk_barge",
    "dusk_mooring",
    "dusk_party_glare",
    "move_pass_launch",
    "night_bridge",
    "night_tanker",
]


def assign_stratum(e: Dict[str, Any], tau: float) -> str:
    p = float(e.get("prob_reliable", 0.0))
    rel = bool(e.get("reliable"))
    if rel or p >= tau:
        return "packaged_reliable"
    if p < CHAR_CUT:
        return "low_score"
    if p < LOW_CUT:
        return "low_midband"
    return "high_midband"


def load_aligned(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def extract_features(doc: Dict[str, Any]) -> Dict[str, Optional[float]]:
    bbox = doc.get("bbox") or {}
    al = doc.get("aligned") or {}
    fd = (al.get("feature_dict") or {}) if isinstance(al.get("feature_dict"), dict) else {}
    ctx = doc.get("context") or {}
    summ = (ctx.get("summary") or {}) if isinstance(ctx.get("summary"), dict) else {}
    pm = (doc.get("pair_meta") or {}).get("dino_proposal_cleanup_stats") or {}
    cls_name = bbox.get("class_name")
    if not isinstance(cls_name, str):
        cls_name = str(cls_name) if cls_name is not None else "unknown"
    n_raw = pm.get("n_raw")
    n_sup = pm.get("n_suppressed")
    sup_ratio = None
    if isinstance(n_raw, (int, float)) and n_raw and isinstance(n_sup, (int, float)):
        sup_ratio = float(n_sup) / float(n_raw)
    return {
        "proposal_class_name": cls_name,
        "dino_score": float(bbox["score"]) if isinstance(bbox.get("score"), (int, float)) else None,
        "water_frac_inside_box": _f(al.get("water_frac_inside_box")),
        "water_frac_in_expanded_roi": _f(al.get("water_frac_in_expanded_roi")),
        "iou_water_mask_box": _f(al.get("iou_water_mask_box")),
        "shoreline_distance_px": _f(al.get("shoreline_distance_px")),
        "box_area_frac_of_frame": _f(fd.get("box_area_frac_of_frame")),
        "frame_water_area_frac": _f(summ.get("water_area_frac")),
        "n_raw": float(n_raw) if isinstance(n_raw, (int, float)) else None,
        "n_kept": float(pm["n_kept"]) if isinstance(pm.get("n_kept"), (int, float)) else None,
        "n_suppressed": float(n_sup) if isinstance(n_sup, (int, float)) else None,
        "suppression_ratio": sup_ratio,
    }


def _f(x: Any) -> Optional[float]:
    if isinstance(x, (int, float)) and not (isinstance(x, float) and math.isnan(x)):
        return float(x)
    return None


def agg_stats(vals: List[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {"mean": None, "std": None, "median": None, "min": None, "max": None, "n": 0}
    return {
        "mean": statistics.mean(vals),
        "std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
        "median": statistics.median(vals),
        "min": min(vals),
        "max": max(vals),
        "n": len(vals),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="e.g. test/run_characterize_sixbag_active_20260419",
    )
    ap.add_argument("--tau-packaged", type=float, default=TAU_DEFAULT)
    args = ap.parse_args()

    run_dir: Path = args.run_dir.resolve()
    events_path = run_dir / "raw" / "events.jsonl"
    out_diag = run_dir / "diagnostics"
    tbl = out_diag / "diagnostics_tables"
    plots = out_diag / "plots"
    for d in (out_diag, tbl, plots):
        d.mkdir(parents=True, exist_ok=True)

    tau = float(args.tau_packaged)
    rows: List[Dict[str, Any]] = []
    for line in open(events_path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        e = json.loads(line)
        bid = str(e.get("bag_id", "unknown"))
        p = float(e.get("prob_reliable", 0.0))
        st = assign_stratum(e, tau)
        apath = Path(str(e.get("aligned_path") or ""))
        feats: Dict[str, Any] = {"proposal_class_name": None}
        if apath.is_file():
            try:
                doc = load_aligned(apath)
                feats = extract_features(doc)
            except Exception:
                feats["proposal_class_name"] = "load_error"
        rows.append(
            {
                "bag_id": bid,
                "prob_reliable": p,
                "reliable": bool(e.get("reliable")),
                "stratum": st,
                **feats,
            }
        )

    # Per-bag strata counts
    strata_keys = ["packaged_reliable", "high_midband", "low_midband", "low_score"]
    bag_strata: Dict[str, Dict[str, int]] = {b: {s: 0 for s in strata_keys} for b in BAGS}
    for r in rows:
        if r["bag_id"] in bag_strata:
            bag_strata[r["bag_id"]][r["stratum"]] += 1

    # Score quantiles per bag
    by_bag_probs: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        by_bag_probs[r["bag_id"]].append(r["prob_reliable"])

    per_bag_quantiles: Dict[str, Any] = {}
    for b in BAGS:
        ps = sorted(by_bag_probs[b])
        if not ps:
            per_bag_quantiles[b] = {}
            continue
        qs = [0.05, 0.25, 0.5, 0.75, 0.95]
        per_bag_quantiles[b] = {
            "n": len(ps),
            **{f"q{int(q*100)}": float(np.quantile(ps, q)) for q in qs},
        }

    # Class distributions
    class_by_bag: Dict[str, Counter] = {b: Counter() for b in BAGS}
    for r in rows:
        b = r["bag_id"]
        cname = r.get("proposal_class_name") or "unknown"
        if b in class_by_bag:
            class_by_bag[b][cname] += 1

    # Cleanup by bag
    cleanup_by_bag: Dict[str, List[float]] = defaultdict(list)
    sup_ratio_by_bag: Dict[str, List[float]] = defaultdict(list)
    for r in rows:
        b = r["bag_id"]
        if r.get("n_raw") is not None:
            cleanup_by_bag[b].append(float(r["n_raw"]))
        if r.get("suppression_ratio") is not None:
            sup_ratio_by_bag[b].append(float(r["suppression_ratio"]))

    # Feature aggregates
    feat_keys = [
        "water_frac_inside_box",
        "water_frac_in_expanded_roi",
        "iou_water_mask_box",
        "shoreline_distance_px",
        "box_area_frac_of_frame",
        "frame_water_area_frac",
        "dino_score",
        "n_suppressed",
        "suppression_ratio",
    ]

    def collect_for(pred) -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = defaultdict(list)
        for r in rows:
            if not pred(r):
                continue
            for k in feat_keys:
                v = r.get(k)
                if isinstance(v, (int, float)):
                    out[k].append(float(v))
        return out

    per_bag_feats = {b: collect_for(lambda r, bb=b: r["bag_id"] == bb) for b in BAGS}
    per_stratum_feats: Dict[str, Dict[str, List[float]]] = {}
    for st in strata_keys:
        per_stratum_feats[st] = collect_for(lambda r, s=st: r["stratum"] == s)

    # Correlation bag-level: mean prob vs mean n_raw vs mean sup_ratio
    bag_means = []
    for b in BAGS:
        ps = [r["prob_reliable"] for r in rows if r["bag_id"] == b]
        nraw = [r["n_raw"] for r in rows if r["bag_id"] == b and r.get("n_raw") is not None]
        sr = [r["suppression_ratio"] for r in rows if r["bag_id"] == b and r.get("suppression_ratio") is not None]
        bag_means.append(
            {
                "bag_id": b,
                "mean_prob": statistics.mean(ps) if ps else None,
                "mean_n_raw": statistics.mean(nraw) if nraw else None,
                "mean_suppression_ratio": statistics.mean(sr) if sr else None,
                "mean_n_suppressed": statistics.mean([r["n_suppressed"] for r in rows if r["bag_id"] == b and r.get("n_suppressed") is not None])
                or None,
            }
        )

    # --- CSV: per_bag_score_strata.csv
    with open(tbl / "per_bag_score_strata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["bag_id", "n_events", "packaged_reliable", "high_midband", "low_midband", "low_score"]
            + [f"q{int(q*100)}" for q in [0.05, 0.25, 0.5, 0.75, 0.95]]
        )
        for b in BAGS:
            qd = per_bag_quantiles.get(b) or {}
            w.writerow(
                [b, qd.get("n", 0)]
                + [bag_strata[b][s] for s in strata_keys]
                + [qd.get(f"q{int(q*100)}", "") for q in [0.05, 0.25, 0.5, 0.75, 0.95]]
            )

    # class_distribution_by_bag.csv
    with open(tbl / "class_distribution_by_bag.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bag_id", "class_name", "count", "fraction_within_bag"])
        for b in BAGS:
            tot = sum(class_by_bag[b].values()) or 1
            for cname, cnt in class_by_bag[b].most_common():
                w.writerow([b, cname, cnt, cnt / tot])

    # class_distribution_by_stratum.csv (global)
    with open(tbl / "class_distribution_by_stratum.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stratum", "class_name", "count", "fraction_within_stratum"])
        for st in strata_keys:
            sub = [r for r in rows if r["stratum"] == st]
            t = len(sub) or 1
            ctr = Counter()
            for r in sub:
                ctr[r.get("proposal_class_name") or "unknown"] += 1
            for cname, cnt in ctr.most_common():
                w.writerow([st, cname, cnt, cnt / t])

    # cleanup_stats_by_bag.csv
    with open(tbl / "cleanup_stats_by_bag.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "bag_id",
                "n_events",
                "mean_n_raw",
                "mean_n_kept",
                "mean_n_suppressed",
                "mean_suppression_ratio",
                "total_suppressed_sum",
            ]
        )
        for b in BAGS:
            br = [r for r in rows if r["bag_id"] == b]
            nr = [float(r["n_raw"]) for r in br if r.get("n_raw") is not None]
            nk = [float(r["n_kept"]) for r in br if r.get("n_kept") is not None]
            ns = [float(r["n_suppressed"]) for r in br if r.get("n_suppressed") is not None]
            sr = [float(r["suppression_ratio"]) for r in br if r.get("suppression_ratio") is not None]
            w.writerow(
                [
                    b,
                    len(br),
                    statistics.mean(nr) if nr else "",
                    statistics.mean(nk) if nk else "",
                    statistics.mean(ns) if ns else "",
                    statistics.mean(sr) if sr else "",
                    sum(ns) if ns else "",
                ]
            )

    def write_feature_csv(path: Path, groups: Dict[str, Dict[str, List[float]]]) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            wo = csv.writer(f)
            wo.writerow(["group", "feature", "n", "mean", "std", "median", "min", "max"])
            for gname, gdata in groups.items():
                for fk in feat_keys:
                    stt = agg_stats(gdata.get(fk) or [])
                    wo.writerow(
                        [
                            gname,
                            fk,
                            stt["n"],
                            stt["mean"] if stt["mean"] is not None else "",
                            stt["std"] if stt["std"] is not None else "",
                            stt["median"] if stt["median"] is not None else "",
                            stt["min"] if stt["min"] is not None else "",
                            stt["max"] if stt["max"] is not None else "",
                        ]
                    )

    write_feature_csv(tbl / "feature_summary_by_bag.csv", per_bag_feats)
    write_feature_csv(tbl / "feature_summary_by_stratum.csv", per_stratum_feats)

    # regime_diagnosis_summary.json
    top_classes_global = Counter()
    for r in rows:
        top_classes_global[r.get("proposal_class_name") or "unknown"] += 1

    summary_doc: Dict[str, Any] = {
        "schema_version": "phase3_regime_diagnosis_v1",
        "run_directory": str(run_dir),
        "packaged_threshold": tau,
        "strata_definitions": {
            "packaged_reliable": "reliable==true OR prob_reliable >= tau",
            "high_midband": "reliable==false AND 0.65 <= prob < tau",
            "low_midband": "reliable==false AND 0.5 <= prob < 0.65",
            "low_score": "prob < 0.5",
        },
        "n_events": len(rows),
        "per_bag_strata_counts": {b: bag_strata[b] for b in BAGS},
        "per_bag_score_quantiles": per_bag_quantiles,
        "top_classes_overall": top_classes_global.most_common(25),
        "class_top_by_stratum": {},
        "bag_level_cleanup_vs_score": bag_means,
        "notes": [
            "Features extracted from aligned JSON: bbox.class_name, aligned.* geometry, context.summary.water_area_frac, pair_meta.dino_proposal_cleanup_stats.",
            "14-D fusion vector is not persisted in aligned records for this run.",
        ],
    }
    for st in strata_keys:
        ctr = Counter()
        for r in rows:
            if r["stratum"] == st:
                ctr[r.get("proposal_class_name") or "unknown"] += 1
        summary_doc["class_top_by_stratum"][st] = ctr.most_common(12)

    out_json = out_diag / "regime_diagnosis_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_doc, f, indent=2)
        f.write("\n")

    # --- Plots
    # 1) Histogram by bag (faceted in one figure - 2x3)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharey=True)
    axes = axes.flatten()
    for i, b in enumerate(BAGS):
        ps = [r["prob_reliable"] for r in rows if r["bag_id"] == b]
        axes[i].hist(ps, bins=20, range=(0, 1), color="steelblue", edgecolor="white")
        axes[i].axvline(tau, color="red", linestyle="--", linewidth=1, label="tau")
        axes[i].axvline(0.65, color="orange", linestyle=":", linewidth=1)
        axes[i].axvline(0.5, color="green", linestyle=":", linewidth=1)
        axes[i].set_title(b.replace("_", " ")[:22])
        axes[i].set_xlabel("prob_reliable")
    axes[0].legend(fontsize=7)
    fig.suptitle("Score histograms by bag (vertical lines: 0.5, 0.65, tau)")
    fig.tight_layout()
    fig.savefig(plots / "score_histogram_by_bag.png", dpi=120)
    plt.close(fig)

    # 2) Stacked strata counts
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(BAGS))
    w = 0.6
    bottom = np.zeros(len(BAGS))
    colors = {"packaged_reliable": "#2ca02c", "high_midband": "#ff7f0e", "low_midband": "#d62728", "low_score": "#7f7f7f"}
    for st in strata_keys:
        h = np.array([bag_strata[b][st] for b in BAGS])
        ax.bar(x, h, w, bottom=bottom, label=st, color=colors.get(st, "#333"))
        bottom = bottom + h
    ax.set_xticks(x)
    ax.set_xticklabels([b.replace("_", "\n") for b in BAGS], fontsize=8)
    ax.set_ylabel("count")
    ax.legend()
    ax.set_title("Strata counts by bag (stacked)")
    fig.tight_layout()
    fig.savefig(plots / "strata_stacked_by_bag.png", dpi=120)
    plt.close(fig)

    # 3) Suppression ratio by bag
    fig, ax = plt.subplots(figsize=(9, 4))
    means = [statistics.mean(sup_ratio_by_bag[b]) if sup_ratio_by_bag[b] else 0 for b in BAGS]
    ax.bar(x, means, color="slategray")
    ax.set_xticks(x)
    ax.set_xticklabels([b.replace("_", "\n") for b in BAGS], fontsize=8)
    ax.set_ylabel("mean suppression_ratio (n_sup/n_raw)")
    ax.set_title("Mean proposal cleanup suppression ratio by bag")
    fig.tight_layout()
    fig.savefig(plots / "cleanup_suppression_ratio_by_bag.png", dpi=120)
    plt.close(fig)

    # 4) Top classes overall (bar)
    topn = top_classes_global.most_common(12)
    if topn:
        fig, ax = plt.subplots(figsize=(10, 4))
        labs = [t[0][:18] for t in topn]
        vals = [t[1] for t in topn]
        ax.barh(labs[::-1], vals[::-1], color="coral")
        ax.set_xlabel("count (all bags)")
        fig.tight_layout()
        fig.savefig(plots / "top_proposal_classes_global.png", dpi=120)
        plt.close(fig)

    # 5) Feature contrast: mean water_frac_inside_box by stratum
    fig, ax = plt.subplots(figsize=(8, 4))
    mns = []
    for st in strata_keys:
        v = per_stratum_feats[st].get("water_frac_inside_box") or []
        mns.append(statistics.mean(v) if v else float("nan"))
    ax.bar(range(len(strata_keys)), mns, tick_label=strata_keys, color="teal")
    ax.set_ylabel("mean water_frac_inside_box")
    ax.set_title("Water overlap inside box by stratum (all bags)")
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(plots / "mean_water_frac_inside_box_by_stratum.png", dpi=120)
    plt.close(fig)

    # 6) mean iou_water_mask_box by stratum
    fig, ax = plt.subplots(figsize=(8, 4))
    mns = []
    for st in strata_keys:
        v = per_stratum_feats[st].get("iou_water_mask_box") or []
        mns.append(statistics.mean(v) if v else float("nan"))
    ax.bar(range(len(strata_keys)), mns, tick_label=strata_keys, color="steelblue")
    ax.set_ylabel("mean IoU water-mask vs box")
    ax.set_title("Alignment IoU (water) by stratum")
    plt.xticks(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(plots / "mean_iou_water_by_stratum.png", dpi=120)
    plt.close(fig)

    print(f"wrote {out_json}")
    print(f"tables -> {tbl}")
    print(f"plots -> {plots}")


if __name__ == "__main__":
    main()
