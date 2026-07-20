# Decision — Grounding DINO as primary proposal branch

**Date:** 2026-04-16  
**Workspace:** `camera_phase3_restart`

## Detector bottleneck (coverage)

Offline comparison on the six-bag benchmark (240 frames) showed **~48% YOLO11 zero-detection frames** vs **systematic proposals** from a maritime-prompted **Grounding DINO** path. That aligns with **proposal starvation** in a **proposal-conditioned** pipeline: if the proposal branch misses objects, downstream fusion / reliability cannot recover them (structural analogy to Feng et al. 2020, *Leveraging Uncertainties for Deep Multi-Modal Object Detection in Autonomous Driving*).

Artifacts: `experiments/detector_coverage_diagnostic/outputs/report/`, `docs/DECISION_SUMMARY_DETECTOR_BOTTLENECK.md`.

## Manual evaluation (human usefulness)

Stratified subset: **36** samples (session from `experiments/manual_eval_detector_quality/`).

| Score | Count |
|-------|------|
| Grounding DINO better | **30** |
| YOLO11 better | **5** |
| Both useful | **1** |
| Neither / unclear | **0** |

Interpretation: DINO is more verbose, but reviewers **strongly preferred** it; extra boxes were usually **operationally useful**, not mere noise.

## Decision

- **Primary active proposal branch:** **Grounding DINO (Hugging Face, `IDEA-Research/grounding-dino-tiny`)** with the maritime text prompt in `configs/paired_stack.yaml`.
- **Canonical proposal JSON:** `data/branch_outputs/proposal/grounding_dino/*.json` (`branch_impl: grounding_dino`).
- **YOLO11:** **Preserved** as baseline / ablation — weights and JSON under `data/branch_outputs/proposal/yolo11/`; config `configs/paired_stack_yolo11_baseline.yaml` writes manifests under `data/paired/baseline_yolo11/`.

No new DINO filtering or NMS heuristics in this step; goal is a **clean switch** to measure **real downstream** Phase 5 effects.

## Implementation pointers

| Item | Location |
|------|----------|
| Adapter | `paired/adapters/grounding_dino_hf.py` |
| Factory | `paired/adapters/proposal_factory.py` |
| Active stack | `configs/paired_stack.yaml` |
| YOLO baseline stack | `configs/paired_stack_yolo11_baseline.yaml` |
| Promote experiment JSON → canonical (no GPU) | `paired/pipelines/promote_grounding_dino_proposals.py` |
| Full re-export (GPU) | `paired/pipelines/export_branch_outputs.py` |
| Regeneration order | `scripts/regenerate_active_stack_grounding_dino.sh` |

## Phase 5 labels

After rebuilding `proposal_paired_manifest.jsonl` and aligned records, regenerate proxy labels; default artifact is `data/labels/reliability_proxy_v2_grounding_dino.jsonl` (`configs/phase5_reliability_train.yaml`). Prior YOLO-era `reliability_proxy_v2.jsonl` remains on disk for comparison until manually removed.
