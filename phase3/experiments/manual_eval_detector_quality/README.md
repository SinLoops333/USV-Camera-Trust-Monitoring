# Manual evaluation — YOLO11 vs Grounding DINO (six-bag subset)

Human usefulness scores for proposal quality on a **small stratified subset** built from existing outputs under `experiments/detector_coverage_diagnostic/`. **Does not rerun detectors.**

## One-time: build subset manifest

```bash
cd ~/catkin_ws/src/4WD_description/src/camera/camera_phase3_restart
export PYTHONPATH=.
python3 experiments/manual_eval_detector_quality/stratify_subset.py
```

- Writes: `experiments/manual_eval_detector_quality/output/subset_manifest.json`
- Reproducible **`stratify.seed`** and **`per_category`** caps in `config.yaml`
- Use **`--force`** to rebuild the subset (labels are untouched)

## Run scoring UI

```bash
cd ~/catkin_ws/src/4WD_description/src/camera/camera_phase3_restart
export PYTHONPATH=.
python3 experiments/manual_eval_detector_quality/run_manual_eval.py
```

### Keys

| Key | Meaning |
|-----|---------|
| **1** | YOLO11 better / more useful |
| **2** | Grounding DINO better / more useful |
| **3** | both useful |
| **4** | neither useful |
| **5** | unclear / skip |
| **b** | back one sample |
| **h** | help (console + on-screen hint) |
| **q** | quit (saves already-written rows; safe to resume) |

**Usefulness:** maritime-relevant proposals, reasonable localization, plausibly useful for downstream proposal–context fusion (not random clutter).

### Outputs (incremental)

- **JSONL (append-only):** `output/labels/manual_scores.jsonl`
- **CSV (append rows):** `output/labels/manual_scores.csv`

Each score appends one line immediately. **Resume:** restart the script; it skips `frame_id`s already present in the JSONL (order follows `subset_manifest.json`).

**Re-scoring:** if you go **back** and score again, a **new** line is appended; `analyze_manual_labels.py` uses the **last** line per `frame_id`.

## Analyze

```bash
python3 experiments/manual_eval_detector_quality/analyze_manual_labels.py
```

Writes `output/labels/summary.json` and prints headline counts.

## Subset categories (mutually exclusive)

1. `both_empty`  
2. `yolo_empty_sup_nonempty`  
3. `high_sup_low_water_iou` — both branches have detections; both max box–water IoU &lt; 0.01  
4. `maritime_labels` — Grounding DINO has a maritime-like phrase in `class_name`  
5. `both_nonempty` — default when both have boxes and not in (3)/(4)  
6. `yolo_only_empty_sup` — rare

Round-robin interleaving mixes categories in the session order.

## Caveats

- On this benchmark, **Grounding DINO has detections on every frame**, so the **`both_empty` bucket is usually empty** (no frames to sample).
- Many dual-detection frames carry a **maritime-like** phrase in the supplemental labels, so they land in **`maritime_labels`** rather than **`both_nonempty`**; **`both_nonempty`** can be sparse or empty.
- If you change the supplemental detector or prompt later, **re-run `stratify_subset.py --force`** to refresh the manifest; existing **labels** still refer to old `frame_id`s and remain valid for analysis history.
