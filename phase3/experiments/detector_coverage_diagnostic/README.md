# Detector coverage diagnostic (Phase 3 restart)

**Status:** Offline comparison harness. The **active** paired stack now defaults to Grounding DINO (`configs/paired_stack.yaml`); this folder remains for metrics/overlays vs **preserved** `data/branch_outputs/proposal/yolo11/`.

## Contents

| File | Purpose |
|------|---------|
| `config.yaml` | Paths, HF model id, thresholds, maritime `text_prompt` |
| `grounding_dino_offline.py` | `GroundingDinoSupplementalDetector` → `ProposalBranchOutput` |
| `run_supplemental_inference.py` | Run on `data/frames/manifest.jsonl` |
| `compare_yolo_vs_supplement.py` | Metrics + curated overlays vs `data/branch_outputs/proposal/yolo11` |
| `SETUP_GROUNDING_DINO.md` | Environment / wrapper notes |

## Docs (project root)

- `docs/EXPERIMENT_DETECTOR_BOTTLENECK_PLAN.md` — short plan  
- `docs/DECISION_SUMMARY_DETECTOR_BOTTLENECK.md` — A–D answers + manual-labeling call  

## Run

```bash
cd ~/catkin_ws/src/4WD_description/src/camera/camera_phase3_restart
export PYTHONPATH=.
python3 experiments/detector_coverage_diagnostic/run_supplemental_inference.py
python3 experiments/detector_coverage_diagnostic/compare_yolo_vs_supplement.py
```

Outputs: `outputs/proposals_grounding_dino_supplement/`, `outputs/report/`, `outputs/overlays_curated/`.
