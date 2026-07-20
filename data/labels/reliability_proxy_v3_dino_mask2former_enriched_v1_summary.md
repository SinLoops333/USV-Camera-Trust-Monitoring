# v3 proxy-label JSONL — first generation summary (2026-04-19)

**Status:** v3 labels exist as a new artifact. **v3 is NOT active.** v2
remains canonical. No training has occurred. No threshold / cleanup /
operating-point has changed.

## Inputs

- **Spec:** `configs/label_spec_reliability_v3.yaml`
  (sha256 `3a362116b014de139b064422a69c300c2178a65f4c6289c54d1d2922115c62f4`)
- **Manifest:** `data/paired/dino_mask2former/v3_label_inputs/proposal_paired_manifest_v3_enriched.jsonl`
  (sha256 `c135fc0bc41f796aee7ec1eb026ce3084cc3bd8f4b1adea497c3ba1f47a6e98b`,
  4456 rows)
- **Generator:** `training/labels/generate_reliability_labels.py` →
  `_run_v3_pipeline` → `assign_proxy_label_v3`

## Command

```bash
python3 training/labels/generate_reliability_labels.py \
  --spec configs/label_spec_reliability_v3.yaml \
  --manifest data/paired/dino_mask2former/v3_label_inputs/proposal_paired_manifest_v3_enriched.jsonl \
  --out_jsonl data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1.jsonl
```

## Outputs

- **Labels JSONL:** `data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1.jsonl`
  (sha256 `3bafc1a6c0e37aa6c3919555cb818cb2c90a305c80b865e793538c717cd18137`,
  4456 rows — one per enriched-manifest row, `n_rows_missing_required_fields = 0`,
  `missing_field_tokens = {}`)
- **Machine report:** `data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1_report.json`
- **This summary:** `data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1_summary.md`

No existing file was overwritten (target JSONL did not exist pre-run;
v2 label JSONL and all configs verified unchanged by sha256).

## Record schema

Per-row example:

```json
{
  "schema_version": "reliability_proxy_label_v3",
  "reliability_label_spec_version": "3.0-draft",
  "generator": "reliability_proxy_rules_v3",
  "label_spec_path": "configs/label_spec_reliability_v3.yaml",
  "label_spec_sha256": "3a362116…",
  "frame_id": "dusk_barge__000000",
  "proposal_index": 0,
  "bag_id": "dusk_barge",
  "proposal_class_name": "rope",
  "target_level": "useful_degraded",
  "target_value": 0.7,
  "sample_weight": 0.9,
  "provenance": {
    "rule_id": "R5_thin_structure_low_iou_expected",
    "rules_fired": ["R5_thin_structure_low_iou_expected"],
    "class_group": "thin_structure",
    "scene_tier": "nominal",
    "target_level": "useful_degraded",
    "missing_fields_used_or_skipped": [],
    "signals": { "score": …, "iou_water_mask_box": …,
                 "water_frac_inside_box": …, "frame_water_area_frac": …,
                 "box_area_frac_of_frame": … }
  }
}
```

## Distributions (all 4456 rows)

### Target level

| target_level    |   n | share  | target_value |
|-----------------|----:|-------:|-------------:|
| useful_degraded | 1813 | 40.7 % |          0.7 |
| ambiguous       | 1320 | 29.6 % |          0.4 |
| not_useful      | 1155 | 25.9 % |          0.0 |
| useful_clear    |  168 |  3.8 % |          1.0 |

Reference (informational only): thresholding `target_value >= 0.5`
yields `{1: 1981, 0: 2475}`. **This is not the runtime threshold.**
Runtime τ ≈ 0.8823 is packaged against v2's binary output and is
frozen.

### target_value histogram

`{0.0: 1155, 0.4: 1320, 0.7: 1813, 1.0: 168}` — exactly the four
levels from the taxonomy; no intermediate values (expected; v3 rules
are first-match categorical → graded value look-up).

### Rule hits

| rule_id                                             |   n |
|-----------------------------------------------------|----:|
| R12_default_ambiguous                               | 1316 |
| R8_shoreline_context_plausible                      | 1176 |
| R2_hard_not_useful_no_support                       | 1153 |
| R5_thin_structure_low_iou_expected                  |  203 |
| R4_structure_over_water_night_degraded              |  203 |
| R6b_watercraft_nominal_context_degraded             |  173 |
| R3_structure_over_water_strong                      |   90 |
| R6_watercraft_useful                                |   78 |
| R9_human_or_dock_context_harbor                     |   53 |
| R9_human_or_dock_context_harbor:downgrade_to_ambiguous | 2 |
| R7_watercraft_night_degraded                        |    7 |
| R10_cross_modal_conflict_irrelevant                 |    2 |
| R11_generic_other_not_useful                        |    2 |
| R1_hard_not_useful_low_score                        |    0 |
| UNMATCHED_FALLBACK                                  |    0 |

`R9:downgrade_to_ambiguous` is R9's legitimate `downgrade_when`
firing (scene lacks waterway context or `cross_modal_conflict`); it
is already counted in the 53 base R9 fires. R1 never fires because
no row has `score < 0.15`; that is a manifest fact, not a spec bug.
Distribution matches the synthetic-perturbation-audit baseline to
the row.

### Class group

| class_group              |   n |
|--------------------------|----:|
| generic_other            | 2025 |
| shoreline_context        | 1181 |
| watercraft               |  711 |
| structure_over_water     |  233 |
| thin_structure           |  203 |
| human_or_dock_context    |  103 |

### Scene tier

| scene_tier               |   n |
|--------------------------|----:|
| nominal                  | 2541 |
| degraded_night_or_glare  | 1915 |

Per-bag counts: `dusk_barge=808, dusk_mooring=898,
dusk_party_glare=769, move_pass_launch=835, night_bridge=380,
night_tanker=766`.

### Sample weight

| sample_weight | n    | comes from                           |
|--------------:|-----:|--------------------------------------|
|          0.45 | 1320 | ambiguous target                     |
|          0.90 | 1813 | useful_degraded target               |
|          1.00 | 1323 | useful_clear (168) + not_useful (1155) |

### Missing / skipped fields

`missing_field_tokens = {}`. Every row's
`provenance.missing_fields_used_or_skipped` is `[]`. No
`required_missing:*` and no `reserved_missing:*` tokens were logged.

## Safety checks (post-run shas vs pre-run shas)

| artifact                                                                          | sha256              | status     |
|-----------------------------------------------------------------------------------|---------------------|------------|
| `data/paired/dino_mask2former/proposal_paired_manifest.jsonl`                     | `7972fbf2…`         | unchanged  |
| `data/paired/dino_mask2former/v3_label_inputs/proposal_paired_manifest_v3_enriched.jsonl` | `c135fc0b…`         | unchanged  |
| `data/labels/reliability_proxy_v2_dino_mask2former.jsonl`                         | `6b5d0d97…`         | unchanged  |
| `configs/label_spec_reliability_v3.yaml`                                          | `3a362116…`         | unchanged  |
| `configs/active_reliability_operating_point.json`                                 | `ff86da03…`         | unchanged  |
| `configs/paired_stack.yaml`                                                       | `32b53370…`         | unchanged  |
| **new: `data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1.jsonl`**    | `3bafc1a6…`         | **created** |

No `outputs/phase5_reliability/run_*_v3*` folder was created.
No training occurred. No other file was modified.

## Caveats (record clearly)

- **Proxy, not truth.** v3 labels remain proxy labels derived from
  class-conditioned rules over detector, segmenter, and cross-modal
  heuristics. They are not human ground truth.
- **v3 is not active.** v2.0 labels remain canonical. v3 JSONL path
  is new.
- **No v3 model exists yet.** No training has been run against these
  labels.
- **No threshold / calibration change.** Runtime τ remains the
  packaged v2 threshold (≈ 0.8823). Any future v3 model must be
  trained in a new `outputs/phase5_reliability/run_*` folder and
  calibrated on its own validation curve.
- **Heuristic cross-modal, not Bayesian.** The enriched manifest's
  cross-modal fields come from
  `scripts/audit_cross_modal_consistency.py` heuristics; they are
  not full Bayesian uncertainties.
- **Manifest-time null fields persist.** `n_raw`, `n_kept`,
  `n_suppressed`, `suppression_ratio` are null in the enriched
  manifest because cleanup stats were not carried in the aligned
  records (clutter term was dropped from `event_instability_score`
  accordingly).
- **`proxy_semantics_gap_candidate` is False everywhere at manifest
  time**, because it requires a runtime `prob_reliable`; this is a
  runtime-only property, not a v3 rule input today.
- **Real-world / image-level robustness testing is a SEPARATE later
  step.** The user has a pre-made real-world / image-level
  perturbation script; it is the appropriate tool for robustness
  tests **after** a v3 model is trained and calibrated. It is NOT
  superseded by this label-generation step or by the earlier
  synthetic-perturbation audit (which tested the rule system only,
  not the sensor input).

## Readiness

**`v3_labels_generated_ready_for_distribution_review`.**

## Next recommended step

Distribution / training-readiness review of this JSONL against the
25-event manual review and the v2 JSONL, **before** any training is
approved. In particular:

1. Cross-check that all 23 human `reliable_useful` rows map to
   `target_level ∈ {useful_clear, useful_degraded}` (not `ambiguous`
   or `not_useful`).
2. Cross-check that R2's 1153 `not_useful` rows remain generic_other
   with genuinely low water support (they should by construction).
3. Decide whether the 29.6 % `ambiguous` rate (1320 rows, mostly
   R12) is acceptable for training or needs a rule-nudge before
   training.

Only **after** this review is approved should a v3 training run be
started in a **new** `outputs/phase5_reliability/run_*` folder. No
τ change. No v2 overwrite.

## Later (future, not this task)

Use the user's premade real-world / image-level perturbation script
for bag / image robustness tests **after** a v3 model is trained and
calibrated — the synthetic perturbation audit completed before
generation only covered rule-system behaviour, not sensor robustness.
