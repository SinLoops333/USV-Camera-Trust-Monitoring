# README — running the v3 failure review GUI

## Prerequisites

- Python 3 with Tkinter (standard library on most Linux setups).
- Optional: Pillow (`pip install pillow`) for image display. Without Pillow,
  the GUI still loads metadata + labels and validates paths; image display
  falls back to a placeholder (useful for remote smoke tests).

## Run

```bash
python3 scripts/review_v3_failure_gui.py \
  --packet test/run_v3_inactive_sixbag_benchmark_20260420/manual_v3_failure_review_gui_packet
```

## Smoke test (no interactive display)

```bash
python3 scripts/review_v3_failure_gui.py \
  --packet test/run_v3_inactive_sixbag_benchmark_20260420/manual_v3_failure_review_gui_packet \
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
