# Phase scaffold summary — readiness for next step

**Workspace:** `camera_phase3_restart`  
**Date:** 2026-04-15

## Deliverables checklist

| # | Deliverable | Status |
|---|-------------|--------|
| 1 | Architecture spec | `docs/ARCHITECTURE_SPEC.md` |
| 2 | Proposal-branch schema | `paired/schemas/proposal.py` + `paired/schemas/json/proposal_branch_output.schema.json` |
| 3 | Context-branch schema | `paired/schemas/context.py` + `paired/schemas/json/context_branch_output.schema.json` |
| 4 | Fusion-input schema | `paired/schemas/fusion.py` + `paired/schemas/json/fusion_input.schema.json` |
| 5 | Paired manifest builder | `paired/pipelines/export_branch_outputs.py`, `build_paired_manifests.py` |
| 6 | Proposal-aligned context | `paired/alignment/proposal_context.py` |
| 7 | Fusion-head module | `paired/fusion/fusion_head.py` |
| 8 | Probabilistic stub | `paired/fusion/probabilistic.py`, `docs/PROBABILISTIC_EXTENSION.md` |

## What is ready

- **Active stack** Grounding DINO + legacy_waterseg (see `configs/paired_stack.yaml`) produces **240** frame-level branch JSON pairs and **~4.5k** proposal-level rows on the current 240-frame manifest (proposal count depends on detector), per-proposal aligned JSON records, and optional ROI mask patches. **YOLO11** snapshot under `data/paired/baseline_yolo11/` (~466 proposal rows historically).
- **Adapters** isolate Ultralytics vs WaterSeg; swapping to YOLO26 or SegFormer is **config + new adapter class**, not a manifest rewrite.
- **FusionHead** runs a placeholder MLP on handcrafted11-D vectors (verify with one pair).

## What is intentionally deferred

- End-to-end training, loss functions, validation metrics.
- Real uncertainty heads and sampling.
- Track linking across frames (`track_id` / `prev_frame_ref` reserved in schema).

## Verdict

The scaffold is **ready for the next phase**: add training loop + probabilistic modules **behind** the existing `ProposalContextPair` / `FusionInput` contracts without restructuring the repo.

**Update (Phase 5):** primary **reliability classification** + proxy label pipeline + **MC dropout** — see `docs/PHASE_5_PLAN.md` and `summaries/PHASE_5_STATUS.md`.
