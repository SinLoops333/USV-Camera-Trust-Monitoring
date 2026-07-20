# V3 offline evaluation / calibration-prep — findings

**Status:** offline evidence only. v3 remains **INACTIVE**. Runtime τ is **unchanged** at packaged v2 ≈ **0.8823**. No active operating-point file was written. No bag benchmark, no rosbag, no image-level perturbation was run. This folder is read-only relative to the active runtime.

**Scope of this document:** evaluate the trained v3 checkpoint `checkpoint_best_pr_auc.pt` against its own validation split, compare it to the degenerate sibling `checkpoint_best.pt`, produce candidate calibration thresholds (offline), and sanity-compare to the v2 reference run. Selection of a runtime τ, promotion to active, bag evaluation, and robustness testing are explicitly **out of scope**.

**Run folder:** `outputs/phase5_reliability/run_v3_enriched_v1_20260420/`
**Primary checkpoint for continuation:** `checkpoint_best_pr_auc.pt` (epoch 3, selection `max_val_pr_auc`).
**Evaluation script:** `scripts/eval_v3_checkpoint_offline.py` (new, read-only — uses existing trainer helpers only).

---

## A. Setup

Files read before running:

- `PROJECT_STATE.md`, `AGENT_HANDOFF.md`, `roadmap.md`, `instructions.md`
- `configs/phase5_reliability_train_v3_enriched_v1.yaml`
- `configs/label_spec_reliability_v3.yaml`
- `data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1_summary.md`
- `data/labels/v3_distribution_review/V3_DISTRIBUTION_REVIEW_FINDINGS.md`
- `outputs/phase5_reliability/v3_soft_label_support_review/SOFT_LABEL_SUPPORT_FINDINGS.md`
- `outputs/phase5_reliability/run_v3_enriched_v1_20260420/summary.json`
- `outputs/phase5_reliability/run_v3_enriched_v1_20260420/metrics.jsonl`
- `outputs/phase5_reliability/run_v3_enriched_v1_20260420/mc_dropout_val.jsonl`
- Existence check for both v3 checkpoints (not re-loaded into context, read as bytes only)
- `training/train_reliability.py` for existing helpers (`collect_val_predictions`, `classification_metrics`, `threshold_calibration_report`, `derived_binary_np`, `evaluate_mc_dropout`, `soft_target_metrics`)
- `training/dataset_reliability.py` (`PairedReliabilityDataset`, `load_reliability_labels`)
- `outputs/phase5_reliability/run_interactfeat_v20_20260416/summary.json` (v2 reference, read-only)

Artifacts produced (all inside the v3 run folder):

- `offline_evaluation_calibration_prep/v3_offline_evaluation_calibration_prep_summary.json`
- `offline_evaluation_calibration_prep/V3_OFFLINE_EVALUATION_CALIBRATION_PREP_FINDINGS.md` (this file)
- `offline_evaluation_calibration_prep/tables/` — `checkpoint_comparison.csv`, `threshold_sweep.csv`, `calibration_candidates.csv`, `validation_score_distribution.csv`, `target_level_score_summary.csv`, `class_group_score_summary.csv`, `error_slice_summary.csv`, `val_predictions.csv`
- `offline_evaluation_calibration_prep/plots/` — `pr_curve.png`, `roc_curve.png`, `score_hist_by_derived_binary.png`, `score_hist_by_target_level.png`, `threshold_vs_prf1.png`, `calibration_reliability.png`

---

## B. Evaluation implementation

- New script `scripts/eval_v3_checkpoint_offline.py` rebuilds the validation loader from the run's own `config_snapshot.yaml` (same paired manifest, same `val_bags = {move_pass_launch, night_tanker}`, same label artifact, same seed). This guarantees exact v3 validation-split reproduction: **n_val = 1601**, derived-binary pos = 782 / neg = 819. No trainer code was modified.
- Both `checkpoint_best.pt` and `checkpoint_best_pr_auc.pt` were loaded into a freshly-initialized `ReliabilityFusionMLP` and evaluated with `collect_val_predictions` + `classification_metrics` + `threshold_calibration_report` + `soft_target_metrics` + `evaluate_mc_dropout` (30 samples).
- Threshold sweep: 0.05–0.95 grid at step 0.01 plus the recorded special points (`0.50`, `threshold_max_val_f1 = 0.8170`, `threshold_max_min_precision_recall = 0.8254`, `threshold_min_precision_0p5_max_recall = 0.0880`).
- Calibration candidates: over a denser 0.01–0.99 grid at step 0.005 (non-active).
- Command run:

```
PYTHONPATH=. python3 scripts/eval_v3_checkpoint_offline.py \
  --run-dir outputs/phase5_reliability/run_v3_enriched_v1_20260420
```

---

## C. Checkpoint comparison

From `tables/checkpoint_comparison.csv`:

| checkpoint | selection | epoch | val PR-AUC | acc @0.5 | P @0.5 | R @0.5 | F1 @0.5 | score_min | score_max | score_median | soft MAE | soft MSE | MC μ̄ | MC var̄ | degenerate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `checkpoint_best.pt` | `min_val_bce` | 10 | 0.4884 | 0.512 | **0.000** | **0.000** | **0.000** | 0.4613 | 0.4613 | 0.4613 | 0.2427 | 0.0804 | 0.509 | 0.040 | **true** |
| `checkpoint_best_pr_auc.pt` | `max_val_pr_auc` | 3 | **0.6206** | 0.583 | 0.542 | 0.948 | 0.690 | 1.3e-5 | 1.000 | 0.830 | 0.343 | 0.188 | 0.307 | 0.188 | false |

- `checkpoint_best.pt` is **degenerate** (score collapsed to a single value 0.4613 → all-negative at t=0.5 on this balanced split). This is the documented min-BCE failure mode on soft targets that motivated the dual-checkpointing policy. It **must not** be used for downstream offline evaluation or for any runtime consideration.
- `checkpoint_best_pr_auc.pt` is the intended v3 evaluation candidate — non-collapsed score distribution, PR-AUC 0.6206, high recall (0.948) at t=0.5 with moderate precision (0.542). MC-dropout variance is meaningful (mean 0.19, p90 0.23 vs the collapsed checkpoint's 0.04).

**Selection for offline continuation: `checkpoint_best_pr_auc.pt`.** Matches the project-wide no-drift rule "do not silently fall back to `checkpoint_best.pt`". The degenerate diagnostic is preserved in `checkpoint_comparison.csv` and `v3_offline_evaluation_calibration_prep_summary.json` for audit.

Values reproduce the run's own `summary.json` (PR-AUC 0.6206, F1@0.5 0.690, `threshold_max_val_f1` 0.8170, `threshold_max_min_precision_recall` 0.8254, soft MAE 0.3434, MC var_mean 0.188).

---

## D. Threshold / calibration-prep results

All rows in `tables/threshold_sweep.csv` (91 grid points + 4 special points) and `tables/calibration_candidates.csv` are flagged `offline_only = true`. **None is a runtime τ.**

Key points on the PR-AUC checkpoint (derived-binary target, n=1601, 782 pos / 819 neg):

| threshold | P | R | F1 | fraction accepted | note |
|---:|---:|---:|---:|---:|---|
| 0.50 | 0.542 | 0.948 | 0.690 | ≈0.85 | trainer summary @ `decision_threshold=0.5` |
| 0.79 | 0.672 | 0.801 | 0.731 | 0.582 | `recall_ge_0p80_max_precision` candidate |
| 0.815 | 0.712 | 0.763 | 0.737 | 0.523 | `precision_ge_0p70_max_recall` candidate |
| 0.820 | 0.729 | 0.758 | 0.744 | 0.508 | **max_f1** candidate |
| 0.825 | 0.730 | 0.757 | 0.743 | 0.507 | **max_min(P,R)** candidate (matches `summary.json` threshold 0.8254) |
| 0.855 | 0.709 | 0.588 | 0.643 | 0.405 | `conservative_v2_like` (recall ≥ 0.50 at max threshold) |
| 0.088 | 0.500 | 0.985 | 0.663 | ≈0.96 | `threshold_min_precision_0p5_max_recall` (trainer summary) |

No grid point reached precision ≥ 0.80 — that candidate is `null` in `tables/calibration_candidates.csv`. This is a **deliberate** note: the model has an inherent precision ceiling around ~0.73 on derived-binary validation with this target mapping.

**Explicit reminder:** these are offline candidates only. They were produced on the same 1601-sample validation split used for training selection, so they are **not** independent test thresholds. Using any of them as a runtime τ is not sanctioned by this task. Packaged v2 runtime τ ≈ 0.8823 is unchanged.

---

## E. Score / calibration sanity

### Per-`target_level` score summary (from `tables/target_level_score_summary.csv`)

| target_level | n | mean | median | q10 | q90 | std |
|---|---:|---:|---:|---:|---:|---:|
| useful_clear | 23 | 0.782 | 0.786 | 0.759 | 0.801 | 0.016 |
| useful_degraded | 759 | 0.806 | 0.859 | 0.732 | 0.873 | 0.161 |
| ambiguous | 457 | 0.552 | 0.665 | 0.087 | 0.917 | 0.308 |
| not_useful | 362 | **0.765** | 0.805 | 0.646 | 0.867 | 0.119 |

- Expected ordering `useful_clear > useful_degraded > ambiguous > not_useful` is **not achieved**. `useful_clear` and `useful_degraded` have nearly identical means (0.78 vs 0.81), `ambiguous` is the lowest, and **`not_useful` means 0.77 — almost as high as the useful classes**. The model separates `ambiguous` from the rest but **does not separate `not_useful` from `useful_degraded`**.
- Useful_clear mean (0.78) > not_useful mean (0.77): formally true, but the gap is 0.01 — not separable.

### Reliability / calibration bins (from `tables/validation_score_distribution.csv`)

| bin | n | mean predicted prob | mean target_value | derived positive rate |
|---|---:|---:|---:|---:|
| 0.0–0.1 | 77 | 0.058 | 0.457 | 0.208 |
| 0.1–0.2 | 53 | 0.143 | 0.430 | 0.151 |
| 0.2–0.3 | 38 | 0.244 | 0.442 | 0.211 |
| 0.3–0.4 | 17 | 0.347 | 0.435 | 0.118 |
| 0.4–0.5 | 49 | 0.452 | 0.418 | 0.143 |
| 0.5–0.6 | 28 | 0.557 | 0.379 | 0.071 |
| 0.6–0.7 | 157 | 0.652 | 0.183 | 0.153 |
| 0.7–0.8 | 288 | 0.764 | 0.445 | 0.365 |
| 0.8–0.9 | **820** | 0.856 | 0.529 | **0.726** |
| 0.9–1.0 | 74 | 0.940 | 0.445 | **0.203** |

- The 0.8–0.9 bin holds 820/1601 (51 %) of validation samples — **severe concentration** around the learned pivot ≈ 0.83.
- Monotonicity is broken in two places: (a) low-score bins 0.0–0.1 vs 0.1–0.2 do not drop; (b) the top bin 0.9–1.0 has only 20 % positive rate, well below the 0.8–0.9 bin at 73 %. The highest-confidence predictions are **not** the most correct, which is a classic sign the head is overfitting to a subset of features/rules.
- Reliability check in `v3_offline_evaluation_calibration_prep_summary.json::readiness_checks.reliability_bins_roughly_monotonic = false`.

### Per `class_group` (join rate 100 %, from `tables/class_group_score_summary.csv`)

| class_group | n | mean score | mean target_value | derived positive rate |
|---|---:|---:|---:|---:|
| shoreline_context | 603 | 0.845 | 0.700 | 1.000 |
| human_or_dock_context | 39 | 0.917 | 0.436 | 0.256 |
| thin_structure | 70 | 0.870 | 0.700 | 1.000 |
| structure_over_water | 75 | 0.674 | 0.405 | 0.133 |
| watercraft | 174 | 0.445 | 0.452 | 0.511 |
| **generic_other** | **640** | **0.664** | **0.206** | **0.000** |

- **`generic_other`**: 640 rows are hard-negative (positive rate 0.000) but the model assigns them mean score 0.66. This is the **dominant failure mode** of the v3 checkpoint: it under-rejects the R2/R11/R12 hard-negative class that makes up 40 % of validation.
- `watercraft`: positive rate 0.51 but mean score only 0.44 → under-confident on a mixed-positive class.
- `shoreline_context` and `thin_structure` are well-handled (100 % positive, high mean score).
- `human_or_dock_context` is over-scored relative to its 26 % positive rate.

### Soft-target reproduction

- MAE = 0.3434, MSE = 0.1876 (identical to `summary.json::val_soft_target_at_best_pr_auc`).
- Interpretation: on a 4-point graded target {0.0, 0.4, 0.7, 1.0}, a MAE of 0.34 means predictions are on average ~one graded step away from the label. Plausible for an under-parameterized 14-D handcrafted head on a soft 4-class target, not great.

### Error slices (at t=0.5, from `tables/error_slice_summary.csv`)

| target_level | n | derived pos rate | pred pos @0.5 | TP | FP | FN | TN |
|---|---:|---:|---:|---:|---:|---:|---:|
| useful_clear | 23 | 1.00 | 1.00 | 23 | 0 | 0 | 0 |
| useful_degraded | 759 | 1.00 | 0.946 | 718 | 0 | 41 | 0 |
| ambiguous | 457 | 0.00 | 0.595 | 0 | 272 | 0 | 185 |
| not_useful | 362 | 0.00 | **0.978** | 0 | 354 | 0 | 8 |

- The model predicts positive on 97.8 % of `not_useful` at t=0.5 — this is the core reason precision/recall collapses away from 0.5 at balanced thresholds.

### Interpretation

Scores are **partially separable** on `ambiguous` vs the rest, **over-permissive on `not_useful` / `generic_other`**, and **slightly mis-ranked at the top end** (0.9–1.0 bin has lower positive rate than 0.8–0.9). The model has learned a useful ranking for "is this ambiguous?" but has not learned to reject the hard-negative class. Calibration is visibly off (`0.8–0.9` is the mode, top bin is an anti-mode).

---

## F. v2 reference sanity comparison

From `run_interactfeat_v20_20260416/summary.json`:

| | v2 reference | v3 (this run) |
|---|---:|---:|
| label mode | binary v2 | soft v3, projected to derived-binary |
| val n | 1601 | 1601 |
| val pos | 59 | 782 |
| val neg | 1542 | 819 |
| val PR-AUC | 0.4808 | 0.6206 |

**The two PR-AUCs are not comparable.** The v2 split has only 59 positives (3.7 %) against a strict `y_reliable` criterion; the v3 split has 782 positives (48.8 %) against the inclusive `useful_clear ∪ useful_degraded → 1` projection. A higher number on v3 does **not** imply a better model — the task is easier.

**Safe claim:** v3 training is healthy relative to a sanity baseline — the PR-AUC checkpoint is non-degenerate (score range ≈ 0–1, median 0.83), while the min-BCE sibling is the expected degenerate minimum. v3 needs **independent, inactive bag-level evaluation** before any runtime conclusion. This is the only comparison claim this document makes.

**Not claimed:** "v3 is better than v2". That would require a common labeling scheme, a held-out test (not the train-time val split), and a controlled inactive bag benchmark.

---

## G. Safety checks

All invariants verified with `sha256sum` at the end of the task. Values match the PROJECT_STATE.md snapshot taken immediately after v3 training finished.

| artifact | sha256 | expected | unchanged |
|---|---|---|---|
| `configs/active_reliability_operating_point.json` | `ff86da03…6695966f` | `ff86da03…` | yes |
| `configs/paired_stack.yaml` | `32b53370…4d80114b2f` | `32b53370…` | yes |
| v2 labels JSONL | `6b5d0d97…d6ba406b` | `6b5d0d97…` | yes |
| v3 labels JSONL | `3bafc1a6…7cd18137` | `3bafc1a6…` | yes |
| v2 ref `checkpoint_best_pr_auc.pt` | `7459f410…329b2425` | `7459f410…` | yes |
| v2 ref `checkpoint_best.pt` | `ba1de615…bce2806f` | `ba1de615…` | yes |
| v2 ref `summary.json` | `945c4415…a261803f` | `945c4415…` | yes |
| v2 ref `metrics.jsonl` | `d49ba668…287ef320d1` | `d49ba668…` | yes |
| v3 `checkpoint_best_pr_auc.pt` | `65487fed…7923730f` | `65487fed…` | yes |
| v3 `checkpoint_best.pt` | `6a8524b4…f9befb66` | `6a8524b4…` | yes |
| v3 `summary.json` | `a316cba3…23928c7` | `a316cba3…` | yes |

No active operating-point file was written. No `configs/paired_stack.yaml` edit. No active-checkpoint symlink change. No v2 artifact overwritten. No rosbag run. No bag benchmark. No image-level perturbation. No v3 label JSONL edit. No v3 training rerun.

---

## H. Readiness decision

Readiness checks (see `v3_offline_evaluation_calibration_prep_summary.json::readiness_checks`):

| check | pass |
|---|:---:|
| PR-AUC ≥ 0.55 | yes (0.6206) |
| score spread ≥ 0.5 | yes (≈ 1.0) |
| soft MAE ≤ 0.50 | yes (0.343) |
| reliability bins roughly monotonic | **no** (top bin 0.9–1.0 is anti-mode) |
| mean(useful_clear) > mean(not_useful) | yes (0.782 > 0.765) — but only by 0.016 |
| best-BCE checkpoint degenerate as expected | yes |

**Readiness label: `v3_checkpoint_metrics_suspicious`.**

Rationale: the PR-AUC-best checkpoint is non-degenerate and usable for a first inactive bag evaluation, but two real issues should be called out before promotion is discussed:

1. **`not_useful` is almost as high-scored as `useful_degraded`** — at t=0.5 the model accepts 97.8 % of `not_useful` rows. This is why balanced-P/R has to push τ up to ≈ 0.83. A bag benchmark with a label-free, human-in-the-loop spot check is the only way to decide whether this is a proxy-label artefact, a feature-vector limitation (14-D handcrafted), or a training recipe issue.
2. **Reliability plot is non-monotonic at the top** — the 0.9–1.0 bin has only 20 % positive rate vs 73 % in 0.8–0.9. This is the kind of inversion a post-hoc calibration (isotonic / Platt) would partially repair, but only on an **independent** test set, not on the training-selection val split.

This is not `v3_checkpoint_ready_for_inactive_packaging` outright — but it is also not `v3_checkpoint_needs_training_review` (training obviously worked: PR-AUC moved, score range spans [0, 1], MC variance is reasonable). `v3_evaluation_script_needs_fix` does not apply (numbers reproduce `summary.json` exactly and the class_group join is 100 %).

---

## I. Recommended next project step

**Exactly one next move:** package an **inactive v3 artefact bundle** for a controlled, inactive v3 bag evaluation. That bundle should include:

- `checkpoint_best_pr_auc.pt` (the primary checkpoint identified here)
- a **new** inactive operating-point JSON (filename must NOT be `configs/active_reliability_operating_point.json`; e.g. `configs/reliability_operating_point_v3_enriched_v1_inactive.json`) that records the offline candidate threshold(s) from `tables/calibration_candidates.csv` with an explicit `active: false` flag
- pointers to `offline_evaluation_calibration_prep/` as the originating evidence folder

**Do NOT** in the next task: change τ, overwrite the active operating-point JSON, update `configs/paired_stack.yaml`, retrain, run rosbag, run a bag benchmark, overwrite v2 artefacts, or run the user's premade real-world / image-level perturbation script.

**Later (after inactive packaging):** run an **inactive** bag benchmark of the v3 checkpoint in a new `test/run_*_v3_inactive_*/` folder for cross-check against the canonical characterize six-bag baseline. Only after that inactive bag benchmark — and only if it corroborates the offline picture — should a proper v3 calibration task be considered on an independent test split.

**Future (reserved, not in the next step):** the user's premade real-world / image-level perturbation script is for **post-calibration robustness testing**, not a substitute for the inactive bag evaluation above.

---

_Document generated 2026-04-20 as part of the offline v3 checkpoint evaluation / calibration-prep task. v3 remains INACTIVE. Runtime τ unchanged (packaged v2 ≈ 0.8823)._
