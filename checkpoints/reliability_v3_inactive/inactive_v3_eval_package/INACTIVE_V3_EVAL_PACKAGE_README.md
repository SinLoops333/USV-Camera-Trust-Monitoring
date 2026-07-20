# Inactive v3 Evaluation Package

Status: **INACTIVE** · readiness = `inactive_v3_package_ready_for_one_bag_eval`
v3 offline readiness (upstream): `v3_checkpoint_metrics_suspicious`

## What this package is

A quarantine/evaluation bundle for the v3 reliability checkpoint trained in
`outputs/phase5_reliability/run_v3_enriched_v1_20260420/`. It collects the
selected checkpoint, the offline-only threshold candidates produced in
`offline_evaluation_calibration_prep/`, and a controlled inactive evaluation
config so that a later task can run a controlled inactive bag-evaluation dry
run on this model without touching the active runtime.

This package is **not** deployment. It does not and must not change the
active reliability operating point or the active checkpoint.

## Checkpoint used

- Selected (primary): `outputs/phase5_reliability/run_v3_enriched_v1_20260420/checkpoint_best_pr_auc.pt`
  - Selection criterion: `max_val_pr_auc`
  - Epoch: 3
  - Validation PR-AUC on v3 derived-binary target: 0.6206
  - Score spread on validation: ~[1.3e-5, 1.0]
- Excluded: `outputs/phase5_reliability/run_v3_enriched_v1_20260420/checkpoint_best.pt`
  - Reason: degenerate min-BCE all-negative behavior. Validation scores
    collapsed to a single value (0.4613); precision = recall = F1 = 0 at
    t=0.5. Do not evaluate this checkpoint.

## Candidate thresholds (offline validation only)

Copied from `offline_evaluation_calibration_prep/tables/calibration_candidates.csv`.
These are candidates on the v3 derived-binary (`target_value >= 0.5`) validation
split (n=1601; 782 pos / 819 neg) and are **NOT** runtime thresholds.

| candidate_label | threshold | P | R | F1 |
|---|---|---|---|---|
| max_f1 | 0.82 | 0.729 | 0.758 | 0.744 |
| max_min_precision_recall | 0.825 | 0.730 | 0.757 | 0.743 |
| precision_ge_0p70_max_recall | 0.815 | 0.712 | 0.763 | 0.737 |
| recall_ge_0p80_max_precision | 0.79 | 0.672 | 0.801 | 0.731 |
| conservative_v2_like_recall_ge_0p50_max_threshold | 0.855 | 0.709 | 0.588 | 0.643 |
| precision_ge_0p80_max_recall | *absent* | — | — | — |

The `precision_ge_0p80_max_recall` slot is present in the schema but no
threshold on the sweep reaches P≥0.80; recorded as `null` with a note.

Characterization-only default (for a later inactive one-bag dry run) is
`max_min_precision_recall` @ 0.825. It is a characterization knob, not a
runtime τ, and is **not** comparable to the active v2 packaged threshold
(~0.8823) because the v3 target definition differs.

## Why v3 is metrics-suspicious

See `offline_evaluation_calibration_prep/V3_OFFLINE_EVALUATION_CALIBRATION_PREP_FINDINGS.md`.
Headline findings (all on the v3 validation split):

- `not_useful` rows: mean predicted_prob ≈ 0.765; at t=0.5, 97.8% are
  predicted positive.
- `useful_degraded` mean predicted_prob ≈ 0.806.
- Reliability bin 0.9–1.0 has derived positive rate 0.203 while bin
  0.8–0.9 has 0.726 (non-monotonic calibration at the top).
- `generic_other` class_group has derived positive rate 0.000 but mean
  score ≈ 0.664.

## Why this package is inactive

v3 is still suspicious: PR-AUC is non-degenerate but the score geometry
mis-ranks `not_useful` and shows non-monotonic top-end calibration. Until a
controlled inactive bag-evaluation provides evidence that the offline
misranking either does or does not matter in practice, v3 must not be
activated, calibrated, or promoted.

## Files

- `INACTIVE_V3_EVAL_PACKAGE_README.md` — this file.
- `inactive_v3_eval_package_summary.json` — machine-readable summary.
- `inactive_v3_operating_point_candidates.json` — operating-point candidates,
  `active: false`.
- `inactive_v3_eval_config.yaml` — controlled evaluation config to be consumed
  by a later inactive bag-evaluation task.
- `tables/packaged_threshold_candidates.csv` — candidates in tabular form.
- `tables/package_safety_checks.csv` — sha256-based invariant checks.

## What NOT to do with this package

- Do **not** write it into `configs/active_reliability_operating_point.json`.
- Do **not** use this checkpoint as the active reliability checkpoint.
- Do **not** modify `configs/paired_stack.yaml`.
- Do **not** call any candidate threshold a runtime τ.
- Do **not** run the full inactive six-bag benchmark before the one-bag
  dry run passes.
- Do **not** run the user's premade real-world / image-level perturbation
  script yet; it is reserved for robustness testing *after* v3 model +
  calibration + bag evaluation.

## Recommended next step

Controlled **inactive v3 one-bag evaluation dry run** using
`inactive_v3_eval_config.yaml` as the evaluation config, with the
`max_min_precision_recall` threshold (0.825) as the characterization
operating point. Active runtime must remain unchanged for the duration.
