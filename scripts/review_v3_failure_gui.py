#!/usr/bin/env python3
"""
Tkinter GUI for the inactive-v3 failure review packet.

Loads a packet built by scripts/build_v3_failure_review_gui_packet.py and lets
the user score each candidate on:
  - reviewer_trust_label   (useful_clear / useful_degraded / ambiguous / not_useful)
  - class_label_assessment (class_correct / class_close_enough /
                            class_wrong_but_context_useful /
                            class_wrong_and_misleading / class_not_important /
                            unsure_class)
  - detection_quality      (good_detection / partial_detection /
                            duplicate_or_nested_box / wrong_object / bad_box /
                            unsure_detection)
  - segmentation_quality   (good_segmentation / partial_segmentation /
                            bad_segmentation / water_mask_missing /
                            reflection_or_glare_breaks_mask /
                            segmentation_not_relevant / unsure_segmentation)
  - context_usefulness     (navigation_useful / waterline_or_shoreline_useful /
                            obstacle_or_vessel_useful / scene_context_useful /
                            irrelevant_background / visual_clutter /
                            unsure_context)
  - issue_tags             (multi-select checkboxes; semicolon-joined on save)
  - confidence             (1..5)
  - reviewer_notes         (free text)

Labels are appended to sheets/v3_failure_review_label_sheet.csv. Progress is
tracked in gui_state/progress.json, autosaved to gui_state/labels_autosave.jsonl,
and CSV backups are rotated under gui_state/backup/.

The GUI never calls model / training / eval code and never writes to
active configs. --smoke loads the packet, validates every image and CSV,
checks autosave is writable, and exits 0 without opening a window.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

TRUST_LABELS = ["useful_clear", "useful_degraded", "ambiguous", "not_useful"]
CLASS_ASSESSMENTS = [
    "class_correct", "class_close_enough", "class_wrong_but_context_useful",
    "class_wrong_and_misleading", "class_not_important", "unsure_class",
]
DETECTION_QUALITY = [
    "good_detection", "partial_detection", "duplicate_or_nested_box",
    "wrong_object", "bad_box", "unsure_detection",
]
SEGMENTATION_QUALITY = [
    "good_segmentation", "partial_segmentation", "bad_segmentation",
    "water_mask_missing", "reflection_or_glare_breaks_mask",
    "segmentation_not_relevant", "unsure_segmentation",
]
CONTEXT_USEFULNESS = [
    "navigation_useful", "waterline_or_shoreline_useful",
    "obstacle_or_vessel_useful", "scene_context_useful",
    "irrelevant_background", "visual_clutter", "unsure_context",
]
ISSUE_TAGS = [
    "generic_false_positive", "crane_tower_false_positive",
    "infrastructure_overaccepted", "watercraft_under_scored",
    "useful_watercraft", "useful_shoreline_context", "useful_degraded_scene",
    "night_glare", "reflection", "blur", "low_light",
    "duplicate_boxes", "nested_boxes", "wrong_class",
    "detector_failure", "segmenter_failure", "detector_segmenter_disagree",
    "low_iou_but_expected_geometry", "box_on_water", "box_on_shore",
    "box_near_waterline", "irrelevant_background",
    "likely_label_rule_problem", "likely_feature_problem",
    "likely_training_problem", "needs_full_dino_overlay_later",
]
CONFIDENCE_CHOICES = ["1", "2", "3", "4", "5"]

FLAT_FIELDS = [
    "review_id", "stratum", "bag_id", "frame_id", "proposal_class_name",
    "prob_reliable", "v3_accept_at_0p825", "v3_above_v2_packaged_0p8823",
    "detector_score", "iou_water_mask_box", "water_frac_inside_box",
    "water_frac_in_expanded_roi", "aligned_path", "overlay_path",
    "thumbnail_path", "source_frame_path_used", "source_frame_time_delta_sec",
]
LABEL_FIELDS = FLAT_FIELDS + [
    "reviewer_trust_label", "class_label_assessment",
    "detection_quality", "segmentation_quality", "context_usefulness",
    "issue_tags", "confidence", "reviewer_notes", "last_updated",
]


def _load_packet(packet_dir: Path) -> Dict[str, Any]:
    mf = packet_dir / "packet_manifest.json"
    if not mf.exists():
        raise FileNotFoundError(f"missing packet_manifest.json under {packet_dir}")
    with open(mf, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(packet_dir / "selected_events" / "review_candidates.json", "r", encoding="utf-8") as f:
        cands = json.load(f)["candidates"]
    return {"manifest": manifest, "candidates": cands}


def _load_sheet(sheet_path: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    if not sheet_path.exists():
        return out
    with open(sheet_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["review_id"]] = row
    return out


def _write_sheet(sheet_path: Path, cands: List[Dict[str, Any]], sheet: Dict[str, Dict[str, str]]) -> None:
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = sheet_path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
        w.writeheader()
        for c in cands:
            base = {k: c.get(k) for k in FLAT_FIELDS}
            prior = sheet.get(c["review_id"], {})
            for k in LABEL_FIELDS[len(FLAT_FIELDS):]:
                base[k] = prior.get(k, "")
            w.writerow(base)
    tmp.replace(sheet_path)


def _autosave(packet_dir: Path, payload: Dict[str, Any]) -> None:
    gsd = packet_dir / "gui_state"
    gsd.mkdir(parents=True, exist_ok=True)
    with open(gsd / "labels_autosave.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(payload) + "\n")


def _backup_sheet(packet_dir: Path) -> None:
    sheet = packet_dir / "sheets" / "v3_failure_review_label_sheet.csv"
    if not sheet.exists():
        return
    bdir = packet_dir / "gui_state" / "backup"
    bdir.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    shutil.copy(sheet, bdir / f"v3_failure_review_label_sheet_{ts}.csv")
    # keep last 10
    backups = sorted(bdir.glob("v3_failure_review_label_sheet_*.csv"))
    for old in backups[:-10]:
        try:
            old.unlink()
        except Exception:
            pass


def _write_progress(packet_dir: Path, idx: int) -> None:
    gsd = packet_dir / "gui_state"
    gsd.mkdir(parents=True, exist_ok=True)
    with open(gsd / "progress.json", "w", encoding="utf-8") as f:
        json.dump({
            "current_index": idx,
            "updated_utc": datetime.datetime.utcnow().isoformat() + "Z",
        }, f, indent=2)


def _read_progress(packet_dir: Path) -> int:
    p = packet_dir / "gui_state" / "progress.json"
    if not p.exists():
        return 0
    try:
        with open(p, "r", encoding="utf-8") as f:
            return int(json.load(f).get("current_index") or 0)
    except Exception:
        return 0


def run_smoke(packet_dir: Path) -> int:
    pk = _load_packet(packet_dir)
    cands = pk["candidates"]
    sheet_path = packet_dir / "sheets" / "v3_failure_review_label_sheet.csv"
    if not sheet_path.exists():
        print(f"[smoke] missing label sheet: {sheet_path}", file=sys.stderr)
        return 2
    sheet = _load_sheet(sheet_path)
    # row/candidate parity
    missing_in_sheet = [c["review_id"] for c in cands if c["review_id"] not in sheet]
    extra_in_sheet = [r for r in sheet if r not in {c["review_id"] for c in cands}]
    # image path check
    missing_overlays: List[str] = []
    for c in cands:
        op = c.get("overlay_path")
        if not op:
            missing_overlays.append(c["review_id"])
            continue
        if not (packet_dir / op).exists():
            missing_overlays.append(c["review_id"])
    # duplicate check
    rids = [c["review_id"] for c in cands]
    dup_ids = [r for r in rids if rids.count(r) > 1]
    # writable autosave
    gsd = packet_dir / "gui_state"
    gsd.mkdir(parents=True, exist_ok=True)
    test_f = gsd / ".writable_test"
    try:
        test_f.write_text("ok", encoding="utf-8"); test_f.unlink()
        writable = True
    except Exception:
        writable = False
    result = {
        "packet_dir": str(packet_dir),
        "n_candidates": len(cands),
        "n_sheet_rows": len(sheet),
        "missing_in_sheet": missing_in_sheet,
        "extra_in_sheet": extra_in_sheet,
        "duplicate_review_ids": sorted(set(dup_ids)),
        "missing_overlays": missing_overlays,
        "n_missing_overlays": len(missing_overlays),
        "autosave_writable": writable,
        "strata_counts": pk["manifest"].get("strata_counts"),
    }
    print(json.dumps(result, indent=2))
    ok = (
        not missing_in_sheet and not extra_in_sheet and not dup_ids
        and writable and len(missing_overlays) <= max(0, int(0.1 * len(cands)))
    )
    return 0 if ok else 3


class ReviewApp:
    def __init__(self, packet_dir: Path, start_index: Optional[int] = None) -> None:
        import tkinter as tk
        from tkinter import ttk, messagebox
        try:
            from PIL import Image, ImageTk  # type: ignore
            self._pil = (Image, ImageTk)
        except Exception:
            self._pil = None

        self.tk = tk; self.ttk = ttk; self.messagebox = messagebox
        self.packet_dir = packet_dir
        pk = _load_packet(packet_dir)
        self.cands = pk["candidates"]
        self.manifest = pk["manifest"]
        self.sheet_path = packet_dir / "sheets" / "v3_failure_review_label_sheet.csv"
        self.sheet = _load_sheet(self.sheet_path)
        if start_index is None:
            start_index = _read_progress(packet_dir)
        self.idx = max(0, min(len(self.cands) - 1, int(start_index)))
        self.show_original = False

        self.root = tk.Tk()
        self.root.title("v3 failure review GUI")
        self.root.geometry("1500x900")

        # Layout: left=image+metadata, right=controls
        left = ttk.Frame(self.root); left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        right = ttk.Frame(self.root); right.pack(side=tk.RIGHT, fill=tk.Y, padx=6, pady=6)

        self.img_label = tk.Label(left, text="(image)", anchor="center", bg="#202020", fg="#aaaaaa")
        self.img_label.pack(fill=tk.BOTH, expand=True)
        self.meta_text = tk.Text(left, height=9, wrap="word", bg="#f6f6f6")
        self.meta_text.pack(fill=tk.X, side=tk.BOTTOM)

        self._build_controls(right)
        self._bind_keys()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._load_current()

    def _build_controls(self, parent: "Any") -> None:
        tk = self.tk; ttk = self.ttk
        # Trust label
        ttk.Label(parent, text="reviewer_trust_label", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.v_trust = tk.StringVar(value="")
        for lbl in TRUST_LABELS:
            ttk.Radiobutton(parent, text=lbl, variable=self.v_trust, value=lbl).pack(anchor="w")
        ttk.Separator(parent, orient="horizontal").pack(fill=tk.X, pady=4)

        ttk.Label(parent, text="class_label_assessment", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.v_cls = tk.StringVar(value="")
        for lbl in CLASS_ASSESSMENTS:
            ttk.Radiobutton(parent, text=lbl, variable=self.v_cls, value=lbl).pack(anchor="w")
        ttk.Separator(parent, orient="horizontal").pack(fill=tk.X, pady=4)

        ttk.Label(parent, text="detection_quality", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.v_det = tk.StringVar(value="")
        for lbl in DETECTION_QUALITY:
            ttk.Radiobutton(parent, text=lbl, variable=self.v_det, value=lbl).pack(anchor="w")
        ttk.Separator(parent, orient="horizontal").pack(fill=tk.X, pady=4)

        ttk.Label(parent, text="segmentation_quality", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.v_seg = tk.StringVar(value="")
        for lbl in SEGMENTATION_QUALITY:
            ttk.Radiobutton(parent, text=lbl, variable=self.v_seg, value=lbl).pack(anchor="w")
        ttk.Separator(parent, orient="horizontal").pack(fill=tk.X, pady=4)

        ttk.Label(parent, text="context_usefulness", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.v_ctx = tk.StringVar(value="")
        for lbl in CONTEXT_USEFULNESS:
            ttk.Radiobutton(parent, text=lbl, variable=self.v_ctx, value=lbl).pack(anchor="w")
        ttk.Separator(parent, orient="horizontal").pack(fill=tk.X, pady=4)

        # Issue tags (multi-select)
        ttk.Label(parent, text="issue_tags (multi)", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.issue_vars: Dict[str, "tk.IntVar"] = {}
        tag_frame = ttk.Frame(parent); tag_frame.pack(fill=tk.X)
        col_count = 2
        for i, tag in enumerate(ISSUE_TAGS):
            v = tk.IntVar(value=0)
            self.issue_vars[tag] = v
            ttk.Checkbutton(tag_frame, text=tag, variable=v).grid(row=i // col_count, column=i % col_count, sticky="w")
        ttk.Separator(parent, orient="horizontal").pack(fill=tk.X, pady=4)

        # Confidence
        ttk.Label(parent, text="confidence (1=low .. 5=very high)", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.v_conf = tk.StringVar(value="")
        for lbl in CONFIDENCE_CHOICES:
            ttk.Radiobutton(parent, text=lbl, variable=self.v_conf, value=lbl).pack(anchor="w", side=tk.LEFT)
        ttk.Separator(parent, orient="horizontal").pack(fill=tk.X, pady=4)

        ttk.Label(parent, text="reviewer_notes", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
        self.notes = tk.Text(parent, height=4, width=34); self.notes.pack(fill=tk.X)

        ttk.Separator(parent, orient="horizontal").pack(fill=tk.X, pady=4)
        # Navigation
        nav = ttk.Frame(parent); nav.pack(fill=tk.X)
        ttk.Button(nav, text="< Prev (b)", command=self._prev).pack(side=tk.LEFT)
        ttk.Button(nav, text="Save (s)", command=self._save).pack(side=tk.LEFT, padx=3)
        ttk.Button(nav, text="Save & Next", command=self._save_next).pack(side=tk.LEFT, padx=3)
        ttk.Button(nav, text="Next (n) >", command=self._next).pack(side=tk.LEFT, padx=3)

        jump = ttk.Frame(parent); jump.pack(fill=tk.X, pady=3)
        ttk.Label(jump, text="Jump to review_id:").pack(side=tk.LEFT)
        self.jump_var = self.tk.StringVar(value="")
        ttk.Entry(jump, textvariable=self.jump_var, width=10).pack(side=tk.LEFT, padx=3)
        ttk.Button(jump, text="Go", command=self._jump).pack(side=tk.LEFT)

        stratums = sorted({c["stratum"] for c in self.cands})
        self.v_filter = self.tk.StringVar(value="(all)")
        filt = ttk.Frame(parent); filt.pack(fill=tk.X, pady=3)
        ttk.Label(filt, text="Filter stratum:").pack(side=tk.LEFT)
        ttk.OptionMenu(filt, self.v_filter, "(all)", "(all)", *stratums, command=self._on_filter).pack(side=tk.LEFT)

        ttk.Button(parent, text="Toggle overlay/thumbnail (t)", command=self._toggle_image).pack(fill=tk.X, pady=3)
        self.progress_var = self.tk.StringVar(value="")
        ttk.Label(parent, textvariable=self.progress_var).pack(anchor="w")

    def _bind_keys(self) -> None:
        r = self.root
        r.bind("1", lambda e: self.v_trust.set("useful_clear"))
        r.bind("2", lambda e: self.v_trust.set("useful_degraded"))
        r.bind("3", lambda e: self.v_trust.set("ambiguous"))
        r.bind("4", lambda e: self.v_trust.set("not_useful"))
        r.bind("q", lambda e: self.v_cls.set("class_correct"))
        r.bind("w", lambda e: self.v_cls.set("class_close_enough"))
        r.bind("e", lambda e: self.v_cls.set("class_wrong_but_context_useful"))
        r.bind("r", lambda e: self.v_cls.set("class_wrong_and_misleading"))
        r.bind("s", lambda e: self._save())
        r.bind("<Control-s>", lambda e: self._save_next())
        r.bind("n", lambda e: self._next())
        r.bind("b", lambda e: self._prev())
        r.bind("t", lambda e: self._toggle_image())

    def _on_filter(self, *_a: Any) -> None:
        val = self.v_filter.get()
        if val == "(all)":
            self._visible_indices = list(range(len(self.cands)))
        else:
            self._visible_indices = [i for i, c in enumerate(self.cands) if c["stratum"] == val]
        if self._visible_indices:
            self.idx = self._visible_indices[0]
        self._load_current()

    @property
    def _visible(self) -> List[int]:
        return getattr(self, "_visible_indices", list(range(len(self.cands))))

    @_visible.setter
    def _visible(self, v: List[int]) -> None:
        self._visible_indices = v

    def _load_current(self) -> None:
        if not self.cands:
            return
        c = self.cands[self.idx]
        # metadata text
        self.meta_text.delete("1.0", self.tk.END)
        lines = [
            f"[{self.idx+1}/{len(self.cands)}] review_id={c['review_id']} stratum={c['stratum']}",
            f"  bag={c['bag_id']} frame_id={c.get('frame_id')}",
            f"  class={c['proposal_class_name']}  prob_reliable={c['prob_reliable']:.4f}  accept@0.825={c['v3_accept_at_0p825']}  >v2_0.8823={c['v3_above_v2_packaged_0p8823']}",
            f"  detector_score={c.get('detector_score')}  iou_water_mask_box={c.get('iou_water_mask_box')}  water_frac_inside_box={c.get('water_frac_inside_box')}",
            f"  aligned_path={c.get('aligned_path')}",
            f"  source_frame_used={c.get('source_frame_path_used')} (Δt={c.get('source_frame_time_delta_sec')}s)",
            "  overlay=" + str(c.get("overlay_path")) + "   thumbnail=" + str(c.get("thumbnail_path")),
        ]
        self.meta_text.insert("1.0", "\n".join(lines))
        self._show_image(c)

        prior = self.sheet.get(c["review_id"], {})
        self.v_trust.set(prior.get("reviewer_trust_label", ""))
        self.v_cls.set(prior.get("class_label_assessment", ""))
        self.v_det.set(prior.get("detection_quality", ""))
        self.v_seg.set(prior.get("segmentation_quality", ""))
        self.v_ctx.set(prior.get("context_usefulness", ""))
        self.v_conf.set(prior.get("confidence", ""))
        self.notes.delete("1.0", self.tk.END)
        self.notes.insert("1.0", prior.get("reviewer_notes", ""))
        prior_tags = set((prior.get("issue_tags") or "").split(";")) - {""}
        for t, v in self.issue_vars.items():
            v.set(1 if t in prior_tags else 0)

        labeled = sum(1 for r in self.sheet.values() if r.get("reviewer_trust_label"))
        self.progress_var.set(f"labeled: {labeled}/{len(self.cands)}")

    def _show_image(self, c: Dict[str, Any]) -> None:
        rel = c.get("thumbnail_path") if self.show_original else c.get("overlay_path")
        if not rel:
            rel = c.get("overlay_path") or c.get("thumbnail_path")
        if not rel:
            self.img_label.configure(image="", text="(no overlay image)")
            self._tk_img = None
            return
        p = self.packet_dir / rel
        if not p.exists():
            self.img_label.configure(image="", text=f"(missing image: {rel})")
            self._tk_img = None
            return
        if self._pil is None:
            self.img_label.configure(image="", text=f"(Pillow not installed)\n{rel}")
            self._tk_img = None
            return
        Image, ImageTk = self._pil
        try:
            im = Image.open(p)
            # fit to panel
            max_w = max(600, self.img_label.winfo_width() or 900)
            max_h = max(400, self.img_label.winfo_height() or 700)
            im.thumbnail((max_w, max_h))
            tk_img = ImageTk.PhotoImage(im)
            self._tk_img = tk_img
            self.img_label.configure(image=tk_img, text="")
        except Exception as ex:
            self.img_label.configure(image="", text=f"(image load failed: {ex})")
            self._tk_img = None

    def _collect_labels(self) -> Dict[str, str]:
        tags = sorted([t for t, v in self.issue_vars.items() if v.get() == 1])
        return {
            "reviewer_trust_label": self.v_trust.get(),
            "class_label_assessment": self.v_cls.get(),
            "detection_quality": self.v_det.get(),
            "segmentation_quality": self.v_seg.get(),
            "context_usefulness": self.v_ctx.get(),
            "issue_tags": ";".join(tags),
            "confidence": self.v_conf.get(),
            "reviewer_notes": self.notes.get("1.0", self.tk.END).strip(),
            "last_updated": datetime.datetime.utcnow().isoformat() + "Z",
        }

    def _save(self) -> None:
        if not self.cands:
            return
        c = self.cands[self.idx]
        lab = self._collect_labels()
        prior = self.sheet.get(c["review_id"], {})
        # don't silently clear existing labels with blanks
        merged = dict(prior)
        for k, v in lab.items():
            if v or k == "last_updated":
                merged[k] = v
        # ensure flat fields present
        for k in FLAT_FIELDS:
            merged.setdefault(k, c.get(k))
        self.sheet[c["review_id"]] = merged
        _write_sheet(self.sheet_path, self.cands, self.sheet)
        _autosave(self.packet_dir, {"review_id": c["review_id"], **lab})
        _backup_sheet(self.packet_dir)
        _write_progress(self.packet_dir, self.idx)

    def _save_next(self) -> None:
        self._save(); self._next()

    def _next(self) -> None:
        vis = self._visible
        try:
            j = vis.index(self.idx)
        except ValueError:
            j = 0
        if j + 1 < len(vis):
            self.idx = vis[j + 1]
        self._load_current()
        _write_progress(self.packet_dir, self.idx)

    def _prev(self) -> None:
        vis = self._visible
        try:
            j = vis.index(self.idx)
        except ValueError:
            j = 0
        if j - 1 >= 0:
            self.idx = vis[j - 1]
        self._load_current()
        _write_progress(self.packet_dir, self.idx)

    def _jump(self) -> None:
        rid = (self.jump_var.get() or "").strip()
        for i, c in enumerate(self.cands):
            if c["review_id"] == rid:
                self.idx = i
                self._load_current()
                return
        self.messagebox.showwarning("jump", f"review_id not found: {rid}")

    def _toggle_image(self) -> None:
        self.show_original = not self.show_original
        self._load_current()

    def _on_close(self) -> None:
        try:
            self._save()
        except Exception:
            pass
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet", required=True, help="packet directory (built by build_v3_failure_review_gui_packet.py)")
    ap.add_argument("--smoke", action="store_true", help="validate and exit without opening a window")
    ap.add_argument("--start-index", type=int, default=None)
    args = ap.parse_args()
    packet_dir = Path(args.packet).resolve()
    if args.smoke:
        sys.exit(run_smoke(packet_dir))
    try:
        app = ReviewApp(packet_dir, start_index=args.start_index)
    except Exception as ex:
        print(f"[gui] failed to start: {ex}", file=sys.stderr)
        sys.exit(2)
    app.run()


if __name__ == "__main__":
    main()
