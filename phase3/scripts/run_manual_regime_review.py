#!/usr/bin/env python3
"""
Interactive keyboard review for manual_regime_review_packet (~25 events).

  python3 scripts/run_manual_regime_review.py \\
    test/run_characterize_sixbag_active_20260419/manual_regime_review_packet

Saves after every label to sheets/regime_review_label_sheet.csv.
State: sheets/regime_review_state.json (resume).

Keys: 1–5 label, b back, h help, q quit (save). Optional confidence 1–3 + note line after label.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import termios
import tty
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

LABEL_BY_KEY = {
    "1": "reliable_useful",
    "2": "ambiguous",
    "3": "not_reliable_or_not_useful",
    "4": "proxy_label_mismatch_suspected",
    "5": "skip_defer",
}


def packet_paths(packet_root: Path) -> Tuple[Path, Path, Path, Path]:
    root = packet_root.resolve()
    return (
        root / "selected_events" / "review_candidates.json",
        root / "sheets" / "regime_review_label_sheet.csv",
        root / "visuals",
        root / "sheets" / "regime_review_state.json",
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
            rid = row.get("review_id", "")
            if rid:
                out[rid] = dict(row)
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
        rid = str(c["review_id"])
        base = by_id.get(rid, {})
        row = {fn: base.get(fn, "") for fn in fieldnames}
        for fn in ("review_id", "bag_id", "stratum", "prob_reliable", "proposal_class_name"):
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
        if is_unlabeled(by_id.get(str(c["review_id"]))):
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


def open_visuals(visuals: Path, review_id: str) -> None:
    d = visuals / review_id
    for name in ("full_dino_plus_mask_overlay.png", "selected_vs_full_side_by_side.png"):
        p = d / name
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
  1  reliable_useful
  2  ambiguous
  3  not_reliable_or_not_useful
  4  proxy_label_mismatch_suspected
  5  skip_defer
  b  back one item
  h  this help
  q  quit and save

After 1–5: optional confidence 1–3 (Enter to skip), then optional note line.
"""
    )


def save_state(state_path: Path, index: int, candidates: List[Dict[str, Any]]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(
        json.dumps(
            {
                "schema_version": "regime_review_state_v1",
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "current_index": index,
                "ordered_review_ids": [str(c["review_id"]) for c in candidates],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def run_review(packet_root: Path) -> None:
    json_path, csv_path, visuals_dir, state_path = packet_paths(packet_root)
    if not json_path.is_file():
        print("missing selected_events/review_candidates.json", file=sys.stderr)
        sys.exit(1)

    candidates = load_candidates(json_path)
    fieldnames = [
        "review_id",
        "bag_id",
        "stratum",
        "proposal_class_name",
        "prob_reliable",
        "reviewer_label",
        "reviewer_confidence",
        "reviewer_notes",
    ]

    by_id = load_label_rows(csv_path)
    idx = first_unlabeled_index(candidates, by_id)
    all_done = all(not is_unlabeled(by_id.get(str(c["review_id"]))) for c in candidates)

    if not sys.stdin.isatty():
        print("stdin is not a TTY; use an interactive terminal.", file=sys.stderr)
        sys.exit(1)

    print_help()
    if all_done:
        print("All items already labeled. Use 'b' from item 0 to edit, or clear reviewer_label column to restart.")

    while 0 <= idx < len(candidates):
        c = candidates[idx]
        rid = str(c["review_id"])
        row = by_id.setdefault(rid, {fn: "" for fn in fieldnames})
        for fn in ("review_id", "bag_id", "stratum", "prob_reliable", "proposal_class_name"):
            if fn in c:
                row[fn] = str(c[fn]) if c[fn] is not None else ""

        print("\n" + "=" * 72)
        print(f" [{idx + 1}/{len(candidates)}]  {rid}")
        print(f"  bag={row.get('bag_id')}  stratum={row.get('stratum')}  p={row.get('prob_reliable')}")
        print(f"  class={row.get('proposal_class_name')}")
        if row.get("reviewer_label"):
            print(f"  (saved: {row.get('reviewer_label')} conf={row.get('reviewer_confidence')})")

        d = visuals_dir / rid
        print("  full_dino_plus_mask:", d / "full_dino_plus_mask_overlay.png")
        print("  side_by_side:", d / "selected_vs_full_side_by_side.png")
        open_visuals(visuals_dir, rid)

        print("  Key (1–5, b, h, q): ", end="", flush=True)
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
        print("  Confidence 1–3 (Enter to skip): ", end="", flush=True)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "packet_dir",
        type=Path,
        help="manual_regime_review_packet directory (under run dir)",
    )
    args = ap.parse_args()
    run_review(args.packet_dir)


if __name__ == "__main__":
    main()
