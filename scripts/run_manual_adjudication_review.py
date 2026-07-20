#!/usr/bin/env python3
"""
Interactive keyboard review for manual_adjudication_packet (15 events).

  python3 scripts/run_manual_adjudication_review.py /path/to/manual_adjudication_packet

Saves after every label to sheets/adjudication_label_sheet.csv (same schema).
Optional: sheets/adjudication_review_state.json (last index + timestamp).

Keys: 1–4 label, b back, h help, q quit (save). Optional confidence + note via line input.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import termios
import tty
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

LABEL_BY_KEY = {
    "1": "plausible_latent_positive",
    "2": "ambiguous",
    "3": "likely_not_useful",
    "4": "deferred",
}

VALID_LABELS = set(LABEL_BY_KEY.values())


def packet_paths(packet_root: Path) -> Tuple[Path, Path, Path, Path]:
    root = packet_root.resolve()
    return (
        root / "selected_events" / "adjudication_candidates.json",
        root / "sheets" / "adjudication_label_sheet.csv",
        root / "visuals",
        root / "sheets" / "adjudication_review_state.json",
    )


def load_candidates(json_path: Path) -> List[Dict[str, Any]]:
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    return list(doc.get("candidates") or [])


def load_label_rows(csv_path: Path) -> Dict[str, Dict[str, str]]:
    if not csv_path.is_file():
        return {}
    out: Dict[str, Dict[str, str]] = {}
    with csv_path.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            aid = row.get("adjudication_id", "")
            if aid:
                out[aid] = dict(row)
    return out


def is_unlabeled(row: Optional[Dict[str, str]]) -> bool:
    if not row:
        return True
    lab = (row.get("reviewer_label") or "").strip()
    return lab == ""


def merge_sheet(
    candidates: List[Dict[str, Any]],
    by_id: Dict[str, Dict[str, str]],
    fieldnames: List[str],
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for c in candidates:
        aid = str(c["adjudication_id"])
        base = by_id.get(aid, {})
        row = {fn: base.get(fn, "") for fn in fieldnames}
        for fn in ("adjudication_id", "bag_id", "stratum", "prob_reliable", "proposal_class_name"):
            if fn in c and fn in fieldnames:
                row[fn] = str(c[fn]) if c[fn] is not None else ""
        rows.append(row)
    return rows


def write_sheet(csv_path: Path, rows: List[Dict[str, str]], fieldnames: List[str]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def first_unlabeled_index(candidates: List[Dict[str, Any]], by_id: Dict[str, Dict[str, str]]) -> int:
    for i, c in enumerate(candidates):
        if is_unlabeled(by_id.get(str(c["adjudication_id"]))):
            return i
    return 0


def getch() -> str:
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    return ch


def open_visuals(visuals: Path, adjudication_id: str) -> None:
    d = visuals / adjudication_id
    primary = d / "full_dino_plus_mask_overlay.png"
    secondary = d / "selected_vs_full_side_by_side.png"
    for p in (primary, secondary):
        if p.is_file():
            try:
                if sys.platform == "darwin":
                    subprocess.Popen(["open", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                else:
                    subprocess.Popen(["xdg-open", str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception:
                pass


def print_help() -> None:
    print(
        """
Keys:
  1  plausible_latent_positive
  2  ambiguous
  3  likely_not_useful
  4  deferred (skip for now)
  b  back one item
  h  this help
  q  quit and save

After 1–4: optional confidence 1–3 (Enter to leave unchanged), then optional note line.
"""
    )


def save_state(state_path: Path, index: int, candidates: List[Dict[str, Any]]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(
        json.dumps(
            {
                "schema_version": "adjudication_review_state_v1",
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "current_index": index,
                "ordered_adjudication_ids": [str(c["adjudication_id"]) for c in candidates],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def run_review(packet_root: Path) -> None:
    json_path, csv_path, visuals_dir, state_path = packet_paths(packet_root)
    if not json_path.is_file():
        print("missing adjudication_candidates.json", file=sys.stderr)
        sys.exit(1)

    candidates = load_candidates(json_path)
    if len(candidates) != 15:
        print(f"warning: expected 15 candidates, got {len(candidates)}", file=sys.stderr)

    fieldnames = [
        "adjudication_id",
        "bag_id",
        "stratum",
        "prob_reliable",
        "proposal_class_name",
        "reviewer_label",
        "reviewer_confidence",
        "reviewer_notes",
    ]

    by_id = load_label_rows(csv_path)
    idx = first_unlabeled_index(candidates, by_id)
    all_done = all(not is_unlabeled(by_id.get(str(c["adjudication_id"]))) for c in candidates)

    if not sys.stdin.isatty():
        print("stdin is not a TTY; use an interactive terminal.", file=sys.stderr)
        sys.exit(1)

    print_help()
    if all_done:
        print("All items already have reviewer_label set. Use 'b' from item 0 to edit, or clear CSV labels to restart.")

    while 0 <= idx < len(candidates):
        c = candidates[idx]
        aid = str(c["adjudication_id"])
        row = by_id.setdefault(aid, {fn: "" for fn in fieldnames})
        for fn in ("adjudication_id", "bag_id", "stratum", "prob_reliable", "proposal_class_name"):
            if fn in c:
                row[fn] = str(c[fn]) if c[fn] is not None else ""

        print("\n" + "=" * 72)
        print(f" [{idx + 1}/{len(candidates)}]  {aid}")
        print(f"  bag={row.get('bag_id')}  stratum={row.get('stratum')}  p={row.get('prob_reliable')}")
        print(f"  class={row.get('proposal_class_name')}")
        ps = c.get("proposal_score")
        wf = c.get("water_area_frac")
        if ps is not None:
            print(f"  proposal_score={ps}")
        if wf is not None:
            print(f"  water_area_frac={wf}")
        if row.get("reviewer_label"):
            print(f"  (saved label: {row.get('reviewer_label')} conf={row.get('reviewer_confidence')} )")

        d = visuals_dir / aid
        p_main = d / "full_dino_plus_mask_overlay.png"
        p_side = d / "selected_vs_full_side_by_side.png"
        p_sel = d / "selected_scored_panel.png"
        p_dino = d / "full_dino_overlay.png"
        print("  Primary (open if viewer available):", p_main)
        print("  Side-by-side:", p_side)
        print("  Also:", p_sel, "|", p_dino)
        open_visuals(visuals_dir, aid)

        print("  Key (1–4, b, h, q): ", end="", flush=True)
        ch = getch()
        print(ch)

        if ch == "q":
            rows = merge_sheet(candidates, by_id, fieldnames)
            write_sheet(csv_path, rows, fieldnames)
            save_state(state_path, idx, candidates)
            print("Saved. Bye.")
            return
        if ch == "h":
            print_help()
            continue
        if ch == "b":
            idx = max(0, idx - 1)
            save_state(state_path, idx, candidates)
            continue
        if ch not in LABEL_BY_KEY:
            print("  unknown key; press h for help")
            continue

        label = LABEL_BY_KEY[ch]
        row["reviewer_label"] = label
        print(f"  -> label={label}")
        print("  Confidence 1–3 (Enter to keep): ", end="", flush=True)
        conf_line = sys.stdin.readline().strip()
        if conf_line in ("1", "2", "3"):
            row["reviewer_confidence"] = conf_line
        print("  Note (optional): ", end="", flush=True)
        note = sys.stdin.readline().rstrip("\n")
        if note:
            row["reviewer_notes"] = note

        rows = merge_sheet(candidates, by_id, fieldnames)
        write_sheet(csv_path, rows, fieldnames)
        save_state(state_path, idx + 1, candidates)
        print("  (saved)")

        idx += 1

    print("Past last item. Saved.")
    rows = merge_sheet(candidates, by_id, fieldnames)
    write_sheet(csv_path, rows, fieldnames)
    save_state(state_path, len(candidates) - 1, candidates)


def smoke_test(packet_root: Path) -> None:
    """Verify CSV write + first-unlabeled logic without TTY."""
    json_path, csv_path, _, _ = packet_paths(packet_root)
    candidates = load_candidates(json_path)
    fieldnames = [
        "adjudication_id",
        "bag_id",
        "stratum",
        "prob_reliable",
        "proposal_class_name",
        "reviewer_label",
        "reviewer_confidence",
        "reviewer_notes",
    ]
    bak = csv_path.with_suffix(".csv.smoke_bak")
    shutil.copy2(csv_path, bak)
    try:
        by_id = load_label_rows(csv_path)
        first = str(candidates[0]["adjudication_id"])
        by_id[first] = by_id.get(first, {})
        by_id[first]["reviewer_label"] = "plausible_latent_positive"
        by_id[first]["reviewer_confidence"] = "2"
        by_id[first]["reviewer_notes"] = "smoke_test_agent"
        rows = merge_sheet(candidates, by_id, fieldnames)
        write_sheet(csv_path, rows, fieldnames)
        by2 = load_label_rows(csv_path)
        assert by2[first]["reviewer_label"] == "plausible_latent_positive"
        j = first_unlabeled_index(candidates, by2)
        assert j == 1, f"expected resume index 1, got {j}"
        print("smoke OK: save + resume index")
    finally:
        shutil.copy2(bak, csv_path)
        bak.unlink(missing_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("packet_dir", type=Path, help="manual_adjudication_packet directory")
    ap.add_argument("--smoke", action="store_true", help="non-interactive CSV roundtrip test (restores CSV)")
    args = ap.parse_args()
    if args.smoke:
        smoke_test(args.packet_dir)
        return
    run_review(args.packet_dir)


if __name__ == "__main__":
    main()
