# Probabilistic extension — paper direction + Phase 5 (course-corrected)

## Intent

The long-term design assumes **uncertainty-aware** proposal and fusion stages (e.g. variance on box regression, class logits, or fusion weights). **Phase 5 (primary)** implements **MC dropout** on the **reliability fusion head**; proposal- and context-branch variance remains future work.

## Code locations

| Component | File | Purpose |
|-----------|------|---------|
| Abstract stub | `paired/fusion/probabilistic.py` | `ProbabilisticExtensionStub`, `NotImplementedProbabilistic`, `register_uncertainty_hooks` |
| Fusion scaffold | `paired/fusion/fusion_head.py` | `pair_to_feature_vector` — handcrafted paired features (also used as classifier input) |
| **Primary Phase 5 head** | `training/model.py` | `ReliabilityFusionMLP` — reliability logits; **dropout** for MC evaluation |
| **MC dropout helper** | `training/mc_dropout.py` | Repeated stochastic forwards → predictive mean / variance of **sigmoid output** |
| **Auxiliary baseline head** | `training/model.py` | `HeteroscedasticFusionMLP` — heteroscedastic **IoU regression** (pretext / side experiment) |
| Trainers | `training/train_reliability.py`, `training/train_iou_baseline.py`, `training/train.py` | Primary vs auxiliary |

## Implemented in Phase 5 (corrected priority)

1. **MC dropout** on the **reliability classifier** — logged in `mc_dropout_val.jsonl` and `summary.json` (`training/train_reliability.py`).
2. **Heteroscedastic IoU regression** — retained as **auxiliary** uncertainty on a regression target (Gaussian NLL), not the primary Phase 5 probabilistic story.

## Planned hooks (not yet implemented)

1. **Proposal regression mean/variance** — second head or MC dropout on detector backbone.
2. **Class logit mean/variance** — Gaussian or Dirichlet approximation; stored per `BBox.logits` + new fields in schema v2.
3. **Sampling during fusion training** — perturb boxes / logits; `ProbabilisticExtensionStub.fusion_sample`.
4. **Full fusion posterior** — Bayesian layer or ensemble beyond MC dropout on the current MLP.

## Schema versioning

When adding variances, bump `schema_version` in `paired/schemas/proposal.py` and document migration in this file.
