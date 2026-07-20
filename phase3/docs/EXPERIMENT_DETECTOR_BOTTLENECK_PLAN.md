# Experiment plan — detector bottleneck vs proposal–context reliability

**Date:** 2026-04-15  
**Scope:** Six bags under `~/bags/usv/newbags_2021` only (240 extracted frames in `data/frames/manifest.jsonl`).  
**Hypothesis:** YOLO11 often produces **no or few** proposals on maritime USV frames, starving overlap with `legacy_waterseg` and depressing reliability features — a **detector coverage / semantic mismatch** effect more than a pure label or fusion-head issue.

## Design

1. **Baseline:** Existing `data/branch_outputs/proposal/yolo11/*.json` and `legacy_waterseg` masks from the paired scaffold.
2. **Supplemental (offline only):** Hugging Face **Grounding DINO tiny** (`IDEA-Research/grounding-dino-tiny`) with a **maritime-oriented text prompt** (see `experiments/detector_coverage_diagnostic/config.yaml`). Same `ProposalBranchOutput` JSON shape, written under `experiments/detector_coverage_diagnostic/outputs/proposals_grounding_dino_supplement/`.
3. **No changes** to Phase 5 training, label specs, or the locked `ProposalBranchAdapter` registration for YOLO11.

## Metrics (decision-oriented)

- Frame-level: fraction with zero detections; mean proposals per frame; per-bag breakdowns.
- Score and box-area distributions (per-proposal).
- **Box vs water mask:** max/mean IoU per frame; heuristic “touches water” (≥5% water in box or IoU ≥0.02).
- Qualitative overlays: YOLO-empty vs supplemental-nonempty; both fail; high supplemental count but low water IoU (suspicious FPs).

## Artifacts

| Output | Path |
|--------|------|
| Supplemental proposal JSON | `experiments/detector_coverage_diagnostic/outputs/proposals_grounding_dino_supplement/` |
| Quantitative report | `experiments/detector_coverage_diagnostic/outputs/report/yolo11_vs_grounding_dino_comparison.json` |
| Markdown tables | `experiments/detector_coverage_diagnostic/outputs/report/comparison_tables.md` |
| Curated overlays | `experiments/detector_coverage_diagnostic/outputs/overlays_curated/` |

## Reproduce

```bash
cd ~/catkin_ws/src/4WD_description/src/camera/camera_phase3_restart
export PYTHONPATH=.
python3 experiments/detector_coverage_diagnostic/run_supplemental_inference.py
python3 experiments/detector_coverage_diagnostic/compare_yolo_vs_supplement.py
```
