# Architecture specification — paired proposal + context scaffold

## 1. Overall system goal

We are rebooting camera-side reasoning toward a **paper-inspired** layout:

1. A **proposal branch** proposes object-level hypotheses (typically detector-driven).
2. A **complementary context branch** supplies scene / region / mask-level structure (typically segmentation- or scene-prior–driven).
3. **Fusion** combines information at the **proposal–context** level (not only global frame scores).
4. The design stays **modular**: backbones and training losses can change without rewriting manifests, adapters, or fusion contracts.
5. **Uncertainty / probabilistic** extensions are planned as first-class hooks (not implemented in this phase).

This document describes **Phase scaffold** only: contracts, data products, and placeholder fusion — **not** final training or calibrated uncertainty.

## 2. How this phase fits the roadmap

| Prior phase | This phase | Next phase (deferred) |
|-------------|------------|------------------------|
| Single-branch benchmark; five independent tracks | **Paired stack + interfaces + manifests + alignment scaffold** | **Phase 5:** primary **reliability classification** + **MC dropout** (`training/`, `docs/PHASE_5_PLAN.md`); auxiliary IoU regression; proposal/class variance; sampling |

We intentionally **emulate** the paper’s structural decomposition (proposal vs context, modular fusion, room for probabilistic outputs). The **default** camera stack uses **Grounding DINO (HF)** proposals + **Mask2Former** (ADE → binary water mask) context (`configs/paired_stack.yaml`). **YOLO11** remains a **proposal** baseline (`configs/paired_stack_yolo11_baseline.yaml`). **legacy_waterseg** and **SegFormer** remain **context** baselines (`configs/paired_stack_dino_legacy_waterseg_baseline.yaml`, `configs/context_ablation/paired_stack_segformer.yaml`); see `docs/DECISION_DEFAULT_CONTEXT_MASK2FORMER.md`.

## 3. Active paired stack (default)

| Role | Active implementation | Baseline / future swaps |
|------|------------------------|-------------------------|
| Proposal | **Grounding DINO** (`GroundingDinoHFAdapter`, `branch_impl: grounding_dino`) | **YOLO11** / **YOLO26** via `YOLOUltralyticsAdapter` + `proposal_factory` |
| Context | **Mask2Former** (`HFADESemanticWaterAdapter`, `branch_impl: mask2former_swin_tiny_ade`) | **legacy_waterseg**, **SegFormer** (`LegacyWaterSegAdapter`, `HFADESemanticWaterAdapter` segformer backend) |

**Rationale:** Proposal coverage is a first-order bottleneck for proposal-conditioned fusion (cf. Feng et al. 2020 — missed proposals cannot be recovered downstream). Human evaluation on a stratified subset favored Grounding DINO over YOLO11; see `docs/DECISION_PRIMARY_PROPOSAL_GROUNDING_DINO.md`.

## 4. Where things happen (static architecture)

```
Frame PNG + manifest
        |
        +------------------------+------------------------+
        |                        |
 ProposalBranchAdapter      ContextBranchAdapter
 (e.g. YOLO11)             (e.g. Mask2Former / legacy_waterseg)
        |                        |
        v                        v
 ProposalBranchOutput      ContextBranchOutput
 (JSON per frame)          (JSON + mask path)
        |                        |
        +------------+-----------+
                     |
 Paired manifests (frame + proposal rows)
                     |
             Proposal-aligned context (per proposal)
                     |
             FusionInput (pairs) --> FusionHead (scaffold)
                     |
        (Future) ProbabilisticExtensionStub
        variance / sampling at proposal + fusion
```

- **Proposal generation:** inside `ProposalBranchAdapter.predict_frame` only. No fusion logic there.
- **Context extraction:** inside `ContextBranchAdapter.predict_frame` + stored mask assets.
- **Pairing:** `paired/pipelines/build_paired_manifests.py` joins by `frame_id`.
- **Proposal-aligned context:** `paired/alignment/proposal_context.py` — features per box (water overlap, expanded ROI, shoreline distance proxy).
- **Fusion:** `paired/fusion/fusion_head.py` — consumes handcrafted vectors now; later, learned embeddings.
- **Uncertainty:** `paired/fusion/probabilistic.py` + `docs/PROBABILISTIC_EXTENSION.md` — **hooks only**.

## 5. Swapping models without redesign

### Stable layers (do **not** rewrite when swapping)

- `paired/schemas/*` — dataclasses + JSON serialization.
- `data/paired/*_manifest.jsonl` — join keys (`frame_id`, paths).
- `paired/alignment/*` — operates on **binary water mask + box**; for ADE masks, extend with semantic histograms in `ContextBranchOutput.branch_meta` and optionally new alignment functions.
- `paired/fusion/fusion_head.py` — adjust `in_features` when feature vectors change; interface stays `ProposalContextPair`.

### Thin, replaceable layers

- `paired/adapters/yolo_ultralytics.py` — change `branch_impl` + weights path.
- `paired/adapters/grounding_dino_hf.py` — HF Grounding DINO; `paired/adapters/proposal_factory.py` selects adapter from `proposal_branch.impl`.
- `paired/adapters/legacy_waterseg_adapter.py` / `paired/adapters/hf_ade_semantic_water_adapter.py` — same `ContextBranchOutput` schema (mask + summary); `paired/adapters/context_factory.py` selects impl from config.

## 6. Paper alignment (honest scope)

We **emulate** the paper’s modular proposal/context/fusion story and reserve **explicit** extension points for probabilistic fusion. We **do not** claim to reproduce every training detail or uncertainty parameterization from the paper in this repository phase.

## 7. Configuration

- **Paired stack:** `configs/paired_stack.yaml`
- **Detector/segmenter weights and device:** `configs/benchmark.yaml` (shared with benchmark harness)

## 8. Reproducible data products

| Artifact | Description |
|----------|-------------|
| `data/branch_outputs/proposal/<impl>/*.json` | `ProposalBranchOutput` per frame (`grounding_dino` or `yolo11`, etc.) |
| `data/branch_outputs/context/<impl>/*.json` | `ContextBranchOutput` per frame |
| `data/branch_outputs/context/legacy_waterseg/masks/*.png` | uint8 water mask |
| `data/paired/frame_paired_manifest.jsonl` | Frame-level join + paths |
| `data/paired/proposal_paired_manifest.jsonl` | One row per proposal |
| `data/paired/aligned/records/*_p*.json` | Full `ProposalContextPair` |

Regenerate:

```bash
cd ~/catkin_ws/src/4WD_description/src/camera/camera_phase3_restart
export PYTHONPATH=.
python3 paired/pipelines/export_branch_outputs.py
python3 paired/pipelines/build_paired_manifests.py
```
