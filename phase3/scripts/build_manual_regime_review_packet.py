#!/usr/bin/env python3
"""
Build stratified manual regime review packet (~25 events) from six-bag characterize run.

Reuses visual pipeline from build_manual_adjudication_packet.py (full DINO re-inference).

Usage:
  python3 scripts/build_manual_regime_review_packet.py \\
    test/run_characterize_sixbag_active_20260419 [--device cuda]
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

TAU_DEFAULT = 0.8823032379150391
LOW_CUT = 0.5
MID_CUT = 0.65


def _load_ba():
    spec = importlib.util.spec_from_file_location(
        "build_manual_adjudication_packet", SCRIPT_DIR / "build_manual_adjudication_packet.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    return mod


def stratum_for(e: Dict[str, Any], tau: float) -> str:
    p = float(e.get("prob_reliable", 0.0))
    rel = bool(e.get("reliable"))
    if rel or p >= tau:
        return "packaged_reliable"
    if p < LOW_CUT:
        return "low_score"
    if p < MID_CUT:
        return "low_midband"
    return "high_midband"


def cls_name(e: Dict[str, Any]) -> str:
    try:
        d = json.loads(Path(str(e["aligned_path"])).read_text(encoding="utf-8"))
        v = (d.get("bbox") or {}).get("class_name")
        return str(v) if v is not None else "unknown"
    except Exception:
        return "unknown"


def enrich_full(e: Dict[str, Any], tau: float, ba: Any) -> Dict[str, Any]:
    ex = ba.enrich(str(e["aligned_path"]))
    ap = str(e["aligned_path"])
    d = {}
    try:
        d = json.loads(Path(ap).read_text(encoding="utf-8"))
    except Exception:
        pass
    al = d.get("aligned") or {}
    fd = al.get("feature_dict") or {}
    pm = (d.get("pair_meta") or {}).get("dino_proposal_cleanup_stats") or {}
    return {
        **ex,
        "stratum": stratum_for(e, tau),
        "water_frac_inside_box": al.get("water_frac_inside_box"),
        "box_area_frac_of_frame": fd.get("box_area_frac_of_frame") if isinstance(fd, dict) else None,
        "n_raw": pm.get("n_raw"),
        "n_kept": pm.get("n_kept"),
        "n_suppressed": pm.get("n_suppressed"),
    }


def quantile_pick(pool: List[Dict[str, Any]], k: int, key=lambda e: float(e["prob_reliable"])) -> List[Dict[str, Any]]:
    if not pool or k <= 0:
        return []
    s = sorted(pool, key=key)
    n = len(s)
    if k >= n:
        return s
    if k == 1:
        return [s[n // 2]]
    idxs = [round(i * (n - 1) / (k - 1)) for i in range(k)]
    seen = set()
    out: List[Dict[str, Any]] = []
    for i in idxs:
        i = min(max(i, 0), n - 1)
        if i not in seen:
            seen.add(i)
            out.append(s[i])
    j = 0
    while len(out) < k and j < n:
        if j not in seen:
            seen.add(j)
            out.append(s[j])
        j += 1
    return out[:k]


def round_robin_classes(
    pool: List[Dict[str, Any]], k: int, class_order: Sequence[str]
) -> List[Dict[str, Any]]:
    """Prefer diversity across named classes first, then fill from pool."""
    by_c: Dict[str, List[Dict[str, Any]]] = {}
    for e in pool:
        c = cls_name(e)
        by_c.setdefault(c, []).append(e)
    for c in by_c:
        by_c[c].sort(key=lambda x: float(x["prob_reliable"]))
    picked: List[Dict[str, Any]] = []
    used_ids = set()
    def uid(e):
        return str(e.get("aligned_path", "")) + str(e.get("wall_time_unix", ""))

    rounds = 0
    while len(picked) < k and rounds < k + 50:
        for c in class_order:
            if len(picked) >= k:
                break
            lst = by_c.get(c, [])
            if not lst:
                continue
            e = lst.pop(0)
            u = uid(e)
            if u not in used_ids:
                used_ids.add(u)
                picked.append(e)
        rounds += 1
        if all(not by_c.get(c, []) for c in class_order):
            break
    # fill remainder by quantile spread from leftovers
    rest = []
    for c in by_c:
        rest.extend(by_c[c])
    for e in sorted(pool, key=lambda x: float(x["prob_reliable"])):
        if len(picked) >= k:
            break
        u = uid(e)
        if u not in used_ids:
            used_ids.add(u)
            picked.append(e)
    return picked[:k]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run_dir = args.run_dir.resolve()
    manifest_path = run_dir / "run_manifest.json"
    events_path = run_dir / "raw" / "events.jsonl"
    if not manifest_path.is_file() or not events_path.is_file():
        print("need run_manifest.json and raw/events.jsonl", file=sys.stderr)
        sys.exit(1)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    project_root = Path(manifest.get("phase3_project_root") or PROJECT_ROOT).resolve()
    tau = float((manifest.get("operating_point") or {}).get("decision_threshold") or TAU_DEFAULT)
    bag_paths = {b["bag_id"]: b["path"] for b in manifest.get("bags", []) if "bag_id" in b and "path" in b}

    rows: List[Dict[str, Any]] = []
    with open(events_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    def pool(bid: str, st: str) -> List[Dict[str, Any]]:
        return [e for e in rows if e["bag_id"] == bid and stratum_for(e, tau) == st]

    # --- A: dusk_party_glare packaged (4), pier bridge / bridge spread
    dpg = pool("dusk_party_glare", "packaged_reliable")
    dpg_pb = [e for e in dpg if cls_name(e) == "pier bridge"]
    dpg_br = [e for e in dpg if cls_name(e) == "bridge"]
    sel_a: List[Tuple[str, Dict[str, Any]]] = []
    for i, e in enumerate(quantile_pick(dpg_pb, 2)):
        sel_a.append((f"DPG_POS_{i+1:02d}", e))
    for i, e in enumerate(quantile_pick(dpg_br, 2)):
        sel_a.append((f"DPG_POS_{i+3:02d}", e))

    # --- B: night_bridge high_midband (6) — only tugboat + building in data (no bridge)
    nb_hi = pool("night_bridge", "high_midband")
    nb_t = [e for e in nb_hi if cls_name(e) == "tugboat"]
    nb_b = [e for e in nb_hi if cls_name(e) == "building"]
    sel_b: List[Tuple[str, Dict[str, Any]]] = []
    for i, e in enumerate(quantile_pick(nb_t, 3)):
        sel_b.append((f"NB_HI_{i+1:02d}", e))
    for i, e in enumerate(quantile_pick(nb_b, 3)):
        sel_b.append((f"NB_HI_{i+4:02d}", e))

    # --- C: move_pass_launch low_midband (5) — building + person only in data
    mpl = pool("move_pass_launch", "low_midband")
    sel_c = []
    rr = round_robin_classes(mpl, 5, ["building", "person"])
    for i, e in enumerate(rr):
        sel_c.append((f"MPL_LOW_{i+1:02d}", e))

    # --- D: dusk_barge low_score rope (4)
    db = [e for e in pool("dusk_barge", "low_score") if cls_name(e) == "rope"]
    sel_d1 = [(f"DB_ROPE_{i+1:02d}", e) for i, e in enumerate(quantile_pick(db, 4))]

    # --- D: night_tanker low_score (4) rope/building mix
    nt_ls = pool("night_tanker", "low_score")
    nt_r = [e for e in nt_ls if cls_name(e) == "rope"]
    nt_b = [e for e in nt_ls if cls_name(e) == "building"]
    sel_d2 = [(f"NT_ROPE_{i+1:02d}", e) for i, e in enumerate(quantile_pick(nt_r, 2))]
    sel_d2 += [(f"NT_BLD_{i+1:02d}", e) for i, e in enumerate(quantile_pick(nt_b, 2))]

    # --- E: dusk_mooring (2): high_midband + next best non-packaged
    dm = [e for e in rows if e["bag_id"] == "dusk_mooring"]
    dm_hi = [e for e in dm if stratum_for(e, tau) == "high_midband"]
    dm_nonp = [e for e in dm if stratum_for(e, tau) != "packaged_reliable"]
    dm_nonp.sort(key=lambda x: -float(x["prob_reliable"]))
    sel_e: List[Tuple[str, Dict[str, Any]]] = []
    if dm_hi:
        sel_e.append(("DM_TAIL_01", dm_hi[0]))
    if len(dm_nonp) >= 2:
        # second: highest non-packaged not same path as first
        first_path = str(sel_e[0][1]["aligned_path"]) if sel_e else ""
        second = next((e for e in dm_nonp if str(e["aligned_path"]) != first_path), dm_nonp[-1])
        sel_e.append(("DM_TAIL_02", second))
    elif len(dm_nonp) == 1 and not sel_e:
        sel_e.append(("DM_TAIL_01", dm_nonp[0]))

    candidates: List[Tuple[str, Dict[str, Any]]] = sel_a + sel_b + sel_c + sel_d1 + sel_d2 + sel_e

    ba = _load_ba()
    root = run_dir / "manual_regime_review_packet"
    sub = {
        "selected_events": root / "selected_events",
        "visuals": root / "visuals",
        "json": root / "json",
        "sheets": root / "sheets",
        "notes": root / "notes",
    }
    for d in sub.values():
        d.mkdir(parents=True, exist_ok=True)

    bundle = ba._bundle()
    rows_out: List[Dict[str, Any]] = []

    sheet_fields = [
        "review_id",
        "bag_id",
        "stratum",
        "proposal_class_name",
        "prob_reliable",
        "reviewer_label",
        "reviewer_confidence",
        "reviewer_notes",
    ]

    notes_path = sub["notes"] / "INSTRUCTIONS.md"
    notes_path.write_text(
        """# Manual regime review packet (~25 events)

## What this is

A **stratified** sample from `test/run_characterize_sixbag_active_20260419/` so a human can judge whether **proxy labels** and **reliability scores** match maritime camera-trust intent **before** any label recalibration, feature work, or threshold change.

## Regimes covered

| Prefix | Intent |
|--------|--------|
| `DPG_POS_*` | Strong packaged positives (dusk_party_glare) — bridge / pier bridge |
| `NB_HI_*` | Night bridge high-midband (below τ, above 0.65) |
| `MPL_LOW_*` | Move pass launch low-midband (0.5–0.65) |
| `DB_ROPE_*` | Dusk barge low-score rope |
| `NT_ROPE_*` / `NT_BLD_*` | Night tanker low-score rope (×2) + building (×2) |
| `DM_TAIL_*` | Dusk mooring upper-tail / non-packaged check |

## What to judge

**Not:** “Is the DINO box pixel-perfect?”

**Yes:** *Should this **proposal** be treated as **reliable / useful** for our USV camera trust system?* (Given water mask context and full proposal field.)

## Visuals (per `visuals/<review_id>/`)

| File | Meaning |
|------|---------|
| `selected_scored_panel.png` | The **scored** proposal + water tint (what the reliability head used). |
| `full_dino_overlay.png` | **All** Grounding DINO proposals on the bag frame (**re-inference**, cleanup ON). |
| `full_dino_plus_mask_overlay.png` | Full DINO on **water mask** tint — primary review view. |
| `selected_vs_full_side_by_side.png` | Selected panel \\| full DINO+mask. |

`json/<review_id>.json` is a copy of the aligned record.

## Labels (`sheets/regime_review_label_sheet.csv`)

Use exactly one of:

1. `reliable_useful` — good candidate for trust / downstream use.
2. `ambiguous` — unclear from image + mask.
3. `not_reliable_or_not_useful` — should not be trusted for this system.
4. `proxy_label_mismatch_suspected` — box/scene ok but proxy or score seems wrong.
5. `skip_defer` — cannot judge (artifact issue, etc.).

**Confidence:** `1` low, `2` medium, `3` high.

## Interactive review (optional)

```bash
python3 scripts/run_manual_regime_review.py test/run_characterize_sixbag_active_20260419/manual_regime_review_packet
```

Keys: `1`–`5` label, `b` back, `h` help, `q` quit (saves). See script header.
""",
        encoding="utf-8",
    )

    # --- Visual generation (same as adjudication packet)
    cv2 = bundle._try_cv2()
    proposal_adapter = None
    try:
        proposal_adapter = ba.load_proposal_adapter_for_packet(project_root, args.device)
    except Exception as ex:
        (sub["notes"] / "generation_notes.txt").write_text(
            f"proposal adapter load failed: {ex}\n", encoding="utf-8"
        )

    report: Dict[str, Any] = {
        "schema_version": "regime_review_visual_report_v1",
        "device": args.device,
        "events": [],
    }

    for rid, e in candidates:
        apath = str(e["aligned_path"])
        vdir = sub["visuals"] / rid
        vdir.mkdir(parents=True, exist_ok=True)
        ev_report: Dict[str, Any] = {"review_id": rid, "status": "ok", "errors": []}

        jdst = sub["json"] / f"{rid}.json"
        if os.path.isfile(apath):
            shutil.copy2(apath, jdst)
        else:
            ev_report["errors"].append("missing aligned JSON")

        bp = bag_paths.get(str(e["bag_id"]), "")
        topic = str(manifest.get("image_topic", "/center_camera/image_color/compressed"))

        if cv2 is None:
            ev_report["errors"].append("no OpenCV")
            ev_report["status"] = "failed"
            report["events"].append(ev_report)
            continue

        try:
            panel = ba.render_selected_scored_panel(bundle, manifest, e, bp, cv2)
            cap = f"{rid} p={float(e['prob_reliable']):.3f}"
            cv2.putText(panel, cap[:95], (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 255, 220), 2)
            cv2.imwrite(str(vdir / "selected_scored_panel.png"), panel)
        except Exception as ex:
            ev_report["errors"].append(f"selected_scored_panel: {ex}")

        ad = json.loads(Path(apath).read_text(encoding="utf-8")) if os.path.isfile(apath) else {}
        ts = float((ad.get("context") or {}).get("timestamp_sec", 0.0))
        mask_path = str(((ad.get("context") or {}).get("mask") or {}).get("path") or "")
        sel_bbox = (ad.get("bbox") or {}).get("xyxy")
        aligned_idx = int(ad.get("proposal_index", 0))
        frame_id = str(ad.get("frame_id", rid))

        bgr = bundle._try_bag_frame(bp, ts, topic) if bp and os.path.isfile(bp) else None
        if bgr is None:
            ev_report["errors"].append("no bag frame")
            ev_report["status"] = "partial"

        mask = bundle._load_mask(mask_path, cv2) if cv2 else None
        base_mask_vis = ba.blend_mask_bgr(bgr, mask, cv2) if bgr is not None and mask is not None else (bgr.copy() if bgr is not None else None)

        if proposal_adapter is None or bgr is None or base_mask_vis is None:
            if proposal_adapter is None:
                ev_report["errors"].append("no proposal adapter")
            ev_report["status"] = "partial"
            report["events"].append(ev_report)
            continue

        try:
            prop_out = proposal_adapter.predict_frame(
                bgr,
                frame_id=frame_id,
                bag_id=str(e["bag_id"]),
                timestamp_sec=ts,
                source_frame_path="regime_review_packet",
            )
            proposals = prop_out.proposals
            ev_report["n_dino_proposals"] = len(proposals)
            sel_xyxy = tuple(float(x) for x in sel_bbox) if sel_bbox and len(sel_bbox) == 4 else (0, 0, 0, 0)
            hi = ba.match_highlight_proposal(proposals, sel_xyxy, aligned_idx) if sel_bbox else None

            dino_vis = ba.draw_proposals_on_bgr(bgr, proposals, cv2, hi, f"{rid} FULL DINO")
            cv2.imwrite(str(vdir / "full_dino_overlay.png"), dino_vis)

            dino_mask = ba.draw_proposals_on_bgr(base_mask_vis, proposals, cv2, hi, f"{rid} FULL DINO + mask")
            cv2.imwrite(str(vdir / "full_dino_plus_mask_overlay.png"), dino_mask)

            sel_p = vdir / "selected_scored_panel.png"
            if sel_p.is_file():
                sel_img = cv2.imread(str(sel_p))
                if sel_img is not None:
                    sbs = ba.hstack_images(cv2, sel_img, dino_mask)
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
            ev_report["status"] = "partial" if ev_report.get("status") == "ok" else ev_report["status"]
        report["events"].append(ev_report)

    (sub["selected_events"] / "visual_generation_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    for rid, e in candidates:
        ex = enrich_full(e, tau, ba)
        vp = {
            "selected_scored_panel": f"visuals/{rid}/selected_scored_panel.png",
            "full_dino_overlay": f"visuals/{rid}/full_dino_overlay.png",
            "full_dino_plus_mask_overlay": f"visuals/{rid}/full_dino_plus_mask_overlay.png",
            "selected_vs_full_side_by_side": f"visuals/{rid}/selected_vs_full_side_by_side.png",
        }
        rows_out.append(
            {
                "review_id": rid,
                "bag_id": e["bag_id"],
                "stratum": ex["stratum"],
                "prob_reliable": float(e["prob_reliable"]),
                "reliable": bool(e.get("reliable")),
                "packaged_threshold": tau,
                "proposal_class_name": ex.get("proposal_class_name"),
                "dino_score": ex.get("proposal_score"),
                "water_frac_inside_box": ex.get("water_frac_inside_box"),
                "box_area_frac_of_frame": ex.get("box_area_frac_of_frame"),
                "n_raw": ex.get("n_raw"),
                "n_kept": ex.get("n_kept"),
                "n_suppressed": ex.get("n_suppressed"),
                "aligned_path": e["aligned_path"],
                "visual_paths": vp,
            }
        )

    master = {
        "schema_version": "phase3_manual_regime_review_packet_v1",
        "run_directory": str(run_dir),
        "n_events": len(rows_out),
        "substitutions": [
            "night_bridge high_midband has no bridge-class proposals in this run — only tugboat and building.",
            "move_pass_launch low_midband has only building and person (no crane) in this run.",
            "night_tanker low-score building samples use review_id prefix NT_BLD_* (not NT_ROPE_*).",
        ],
        "candidates": rows_out,
    }
    (sub["selected_events"] / "review_candidates.json").write_text(
        json.dumps(master, indent=2) + "\n", encoding="utf-8"
    )

    csv_fields = list(rows_out[0].keys()) if rows_out else []
    csv_fields = [c for c in csv_fields if c != "visual_paths"] + [
        "visual_selected",
        "visual_full_dino_mask",
        "visual_side_by_side",
    ]
    with (sub["selected_events"] / "review_candidates.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields, extrasaction="ignore")
        w.writeheader()
        for r in rows_out:
            vp = r.get("visual_paths") or {}
            row = {k: r.get(k) for k in r if k != "visual_paths"}
            row["visual_selected"] = vp.get("selected_scored_panel", "")
            row["visual_full_dino_mask"] = vp.get("full_dino_plus_mask_overlay", "")
            row["visual_side_by_side"] = vp.get("selected_vs_full_side_by_side", "")
            w.writerow(row)

    with (sub["sheets"] / "regime_review_label_sheet.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sheet_fields)
        w.writeheader()
        for r in rows_out:
            w.writerow(
                {
                    "review_id": r["review_id"],
                    "bag_id": r["bag_id"],
                    "stratum": r["stratum"],
                    "proposal_class_name": r.get("proposal_class_name") or "",
                    "prob_reliable": r["prob_reliable"],
                    "reviewer_label": "",
                    "reviewer_confidence": "",
                    "reviewer_notes": "",
                }
            )

    ok = sum(1 for x in report["events"] if x.get("n_dino_proposals") is not None)
    print(f"[regime_review_packet] wrote {root}; full DINO ok for {ok}/{len(candidates)} events")


if __name__ == "__main__":
    main()
