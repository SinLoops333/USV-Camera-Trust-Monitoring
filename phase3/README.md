# Camera Phase 3 restart — detector/segmenter benchmark workspace

This folder is a **clean benchmark lab** for the camera-trust reboot. It does **not** implement fusion, trust curves, or detector–segmenter pairing. Each model track runs **independently** on the **same** bag-derived frames.

## Layout

| Path | Purpose |
|------|---------|
| `reference_notes/` | What we read from the old project and bags (topics, paths, verdicts). |
| `configs/` | YAML for extraction limits, paths, model defaults. |
| `scripts/` | Bag inspection, frame extraction, aggregate benchmarking. |
| `models/<track>/` | Per-track `infer.py`, `SETUP.md`, optional `config.yaml`. |
| `environments/` | Consolidated pip hints (`requirements-phase3.txt`). |
| `data/frames/` | Extracted PNGs + manifest (gitignored bulk; manifest committed or regenerated). |
| `outputs/` | Per-track overlays, raw logs, JSON metrics. |
| `logs/` | Command transcripts and setup attempts. |
| `summaries/` | Per-model writeups and the cross-track comparison tables. |

## Quick start

1. Source ROS Noetic (needed for `rosbag` Python API):

   ```bash
   source /opt/ros/noetic/setup.bash
   ```

2. Inspect bags and write a report:

   ```bash
   cd ~/catkin_ws/src/4WD_description/src/camera/camera_phase3_restart
   python3 scripts/inspect_bags.py --config configs/extraction.yaml
   ```

3. Extract a **shared** frame dataset (subset configurable in `configs/extraction.yaml`):

   ```bash
   python3 scripts/extract_frames.py --config configs/extraction.yaml
   ```

4. Run one track (examples):

   ```bash
   python3 models/legacy_waterseg/infer.py --config configs/benchmark.yaml
   python3 models/yolo11/infer.py --config configs/benchmark.yaml
   ```

5. Run all tracks that are implemented on this machine:

   ```bash
   ./scripts/run_all_tracks.sh
   ```

   Default `configs/benchmark.yaml` uses `max_frames: 0` to consume the **full** extracted manifest (currently 240 frames). For a quick test, set `max_frames` to a small integer.

6. Optional overlay sanity check:

   ```bash
   python3 scripts/verify_outputs.py --track legacy_waterseg
   ```

## Paired proposal + context scaffold (roadmap phase)

Modular stack: default **Grounding DINO** (proposal) + **legacy_waterseg** (context); **YOLO11** baseline config in `configs/paired_stack_yolo11_baseline.yaml`. See `docs/ARCHITECTURE_SPEC.md` and `docs/DECISION_PRIMARY_PROPOSAL_GROUNDING_DINO.md`.

```bash
export PYTHONPATH=.
python3 paired/pipelines/export_branch_outputs.py
python3 paired/pipelines/build_paired_manifests.py
```

Schemas: `paired/schemas/` (Python + `paired/schemas/json/*.schema.json`). Fusion placeholder: `paired/fusion/`.

## Old project (read-only)

The previous pipeline lives alongside this folder under:

`~/catkin_ws/src/4WD_description/src/camera/`

Do **not** modify it from this phase. Prefer linking or documenting paths in `reference_notes/`.

## Bag location

Default: `~/bags/usv/newbags_2021/`

Center-camera stream used for benchmarking: **`/center_camera/image_color/compressed`** (`sensor_msgs/CompressedImage`), consistent across the six primary USV bags checked for this restart.
