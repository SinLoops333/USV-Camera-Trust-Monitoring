# Phase 5 status — course-corrected handoff (2026-04-15, updated 2026-04-16)

## What is **primary**

| Item | Location |
|------|----------|
| **Task** | Proposal–context **reliability classification** \(p(r{=}1)\) with **proxy** labels |
| **Labels (active)** | `training/labels/generate_reliability_labels.py` + **`configs/label_spec_reliability_v2.yaml`** → **`data/labels/reliability_proxy_v2_dino_mask2former.jsonl`** (+ report) |
| **Features** | Handcrafted paired vector (**14-D** with interaction terms) via `training/features.pair_to_handcrafted_fusion_vector` |
| **Model** | `training/model.ReliabilityFusionMLP` |
| **Uncertainty** | `training/mc_dropout.py` — MC stochastic forwards, predictive mean / variance of **probability** |
| **Train** | `training/train_reliability.py` or `PYTHONPATH=. python3 training/train.py --config configs/phase5_reliability_train.yaml` |
| **Deploy / eval default** | **`configs/active_reliability_operating_point.json`** — PR-AUC checkpoint + **calibrated threshold** (not 0.5); see **`docs/ACTIVE_RELIABILITY_OPERATING_POINT.md`** |
| **Eval packaged model** | `PYTHONPATH=. python3 training/eval_reliability_operating_point.py` |

**Prerequisite:** run the label generator before training (see `docs/PHASE_5_PLAN.md`).

## What is **auxiliary / baseline**

| Item | Location |
|------|----------|
| **Task** | Heteroscedastic **IoU regression** (global-only 7-D input, no overlap in \(x\)) |
| **Model** | `training/model.HeteroscedasticFusionMLP` |
| **Train** | `training/train_iou_baseline.py` or `python3 training/train.py --task iou_baseline --config configs/phase5_iou_baseline.yaml` |

## What data exists

| Corpus | Notes |
|--------|--------|
| **Benchmark** | 6 bags in `~/bags/usv/newbags_2021/` — topic-validated; drives current 240-frame paired manifests |
| **Broader inventory** | `docs/BAG_INVENTORY.md` — ~94 bags under `~/bags/`, including extra `usv/` files and `new_bags/out_uniform_batch/` — **not** default Phase 5 training until re-validated |

## What is implemented

- `ProposalContextPair.from_dict` (`paired/schemas/fusion.py`)
- Label versioning (spec SHA-256 in label rows + report)
- Weighted BCE, bag-level splits, checkpoints, `metrics.jsonl`, MC eval log `mc_dropout_val.jsonl`
- `training/config_utils.merge_paired_stack_paths` for stack-aware manifests

## What remains for later phases

- Train on expanded bag sets after topic inspection
- Human or stronger supervision replacing proxy rules
- Proposal/class probabilistic heads and fusion sampling (paper-style)
- Learned embedding towers in place of handcrafted fusion features

## Specs to read

1. `docs/PHASE_5_PLAN.md` — full corrected Phase 5 definition  
2. `docs/BAG_INVENTORY.md` — storage-wide bag survey  
3. `docs/PROBABILISTIC_EXTENSION.md` — uncertainty priorities (MC primary)
