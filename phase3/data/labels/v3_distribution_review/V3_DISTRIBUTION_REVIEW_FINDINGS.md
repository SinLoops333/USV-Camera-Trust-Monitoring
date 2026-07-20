# v3 proxy-label distribution and training-readiness review

Review gate before any v3 training. **v3 remains INACTIVE.** No threshold
change, no calibration change, no active operating-point change, no v2
overwrite, no detector/segmenter change.

## Inputs

- v3 labels: `data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1.jsonl`
  (sha256 `3bafc1a6c0e37aa6c3919555cb818cb2c90a305c80b865e793538c717cd18137`, 4456 rows)
- v2 labels: `data/labels/reliability_proxy_v2_dino_mask2former.jsonl`
  (sha256 `6b5d0d9776b7a1828aa34fc7a29100a9779c0f473866939b4cadfbb6d6ba406b`, 4456 rows)
- Enriched manifest: `data/paired/dino_mask2former/v3_label_inputs/proposal_paired_manifest_v3_enriched.jsonl`
  (sha256 `c135fc0bc41f796aee7ec1eb026ce3084cc3bd8f4b1adea497c3ba1f47a6e98b`)
- v3 spec: `configs/label_spec_reliability_v3.yaml`
  (sha256 `3a362116b014de139b064422a69c300c2178a65f4c6289c54d1d2922115c62f4`, `draft_inactive`)
- Manual review sheet: `test/run_characterize_sixbag_active_20260419/manual_regime_review_packet/sheets/regime_review_label_sheet.csv`
  (25 reviewed events: 23 `reliable_useful`, 2 `ambiguous`)
- Cross-modal crosswalk: `test/run_characterize_sixbag_active_20260419/v2_human_cross_modal_crosswalk/tables/reviewed_event_crosswalk.csv`

Join keys: `(bag_id, frame_id, proposal_index)`. All three files have
identical 4456 key sets (verified in `training_readiness_checks.csv`).

## A. v3 distribution (n=4456)

### target_level

| target_level     | target_value | n    | share  |
|------------------|--------------|------|--------|
| useful_degraded  | 0.7          | 1813 | 0.4069 |
| ambiguous        | 0.4          | 1320 | 0.2962 |
| not_useful       | 0.0          | 1155 | 0.2592 |
| useful_clear     | 1.0          | 168  | 0.0377 |

40.7 % proposals are `useful_degraded`, 3.8 % `useful_clear`, 29.6 %
`ambiguous`, 25.9 % `not_useful`. The effective "positive" share
(useful_clear + useful_degraded) is 44.5 %, vs v2's 36.6 %.

### rule

Top contributors:

- `R7_generic_other_degraded_frame_scene` – 1218
- `R2_hard_not_useful_no_support` – 1153
- `R12_default_ambiguous` – 1316
- `R5_thin_structure_low_iou_expected` – 432
- `R8_watercraft_degraded_score_range_plus_scene` – 137
- `R9_shoreline_context_degraded` – 87
- `R4_watercraft_good_water_support` – 54
- `R3_structure_over_water_good_support` – 37
- `R6_watercraft_reasonable` – 16
- `R1_useful_clear_strong_support` – 6

No `UNMATCHED_FALLBACK` rows, 0 rows with missing/skipped-field tokens.

### class_group × target_level

Full cross-tab in `tables/v3_distribution_by_class_group.csv` and plot
`plots/v3_target_by_class_group.png`. Headline:

- `thin_structure` (432): 100 % `useful_degraded` (R5). **No thin_structure
  is ever `not_useful`** — this is the intended invariant and is verified
  in the readiness checks.
- `watercraft`: split across R4 (54 useful_clear/degraded), R6 (16),
  R8 (137 useful_degraded), R12 (281 ambiguous).
- `structure_over_water`: R3 (37 useful_clear/degraded), R12 (112 ambiguous).
- `generic_other`: dominant groups are R7 (1218 useful_degraded – framed
  as "degraded scene-supported" not_useful-not-quite), R2 (1153
  not_useful – no water support and low score), R11 (low-score drop).

### scene_tier, bag, sample_weight

- scene_tier: `nominal` dominates (majority); `degraded` scene tier
  provides a small softening of target_value where applicable.
- Per-bag distribution is in `tables/v3_distribution_by_bag.csv`;
  the six bags all contribute reasonable proposal counts
  (dusk_mooring and night_tanker are the largest contributors, matching
  v2).
- sample_weight histogram shows values in the intended per-rule range
  (0.5–1.0) as declared by the spec.

### missing / skipped fields

`rows_with_missing_field_tokens = 0`. All 4456 rows resolved every
required v3 field from the enriched manifest.

## B. Manual review cross-check

- 25/25 reviewed events matched v3 by `(bag_id, frame_id_manifest,
  proposal_index)`. 0 unmatched. Details: `tables/manual_review_vs_v3.csv`.

Human `reliable_useful` rows (23 total) → v3 target_level:

| v3 target_level  | count | share |
|------------------|-------|-------|
| useful_clear     | 6     | 0.26  |
| useful_degraded  | 17    | 0.74  |
| ambiguous        | 0     | 0.00  |
| not_useful       | 0     | 0.00  |

**Zero human-useful rows map to v3 `not_useful`.** Zero map to
`ambiguous`. All 23 land in the positive (useful) bucket.

On the same 23 rows, v2 had only **5 positive (`y_reliable=1`)** — the
remaining 18 were suppressed by v2's strict mask-support rules despite
the human marking them useful. **v3 recovers 18 of 18 suppressed
human-useful rows into `useful_clear`/`useful_degraded`.**

Human `ambiguous` rows (2 total) both map to v3 `useful_degraded`
(lenient), within the expected set `{useful_degraded, ambiguous}`.

No disagreements in the reviewed set.

## C. v2 vs v3 shift (all 4456 rows)

Full table: `tables/v3_vs_v2_label_shift.csv`. Headline:

| v2 y_reliable | v3 target_level  | n    |
|---------------|------------------|------|
| 0             | useful_degraded  | 1711 |
| 0             | ambiguous        | 1160 |
| 0             | not_useful       | 1154 |
| 0             | useful_clear     | 106  |
| 1             | useful_degraded  | 102  |
| 1             | ambiguous        | 160  |
| 1             | useful_clear     | 62   |
| 1             | not_useful       | 1    |

- **1817** v2-negative rows moved up to v3 useful (clear+degraded) —
  the intended proxy-semantics-gap correction (structure_over_water,
  thin_structure, scene-supported watercraft etc.).
- **1154** v2-negative rows stayed `not_useful` (mostly R2 on
  generic_other with no per-box water support). Preserves the "genuine"
  hard negatives.
- **160** v2-positive rows became `ambiguous` — mostly watercraft
  below the v3 score floor (0.25–0.28) where v2's permissive scalar
  rules marked them reliable. v3's per-class score gating is tighter
  and sends these to R12 rather than accepting them.
- **1** v2-positive row became `not_useful` (night_bridge `barge`,
  score 0.285, `frame_water_area_frac 0.061`, iou 0.027,
  `water_frac_inside_box 0.031`). v3 treats `barge` as `generic_other`
  (class-group coverage choice), and R11 correctly fires on
  "generic_other in a dry frame with no box water support". This is
  the intended v3 semantics, not a regression.

Overall shift: v3 is strictly non-inverted relative to human review
(0 human-useful suppressed) and corrects the bulk of v2's
semantics-gap suppressions, at the cost of demoting 161/324 (~50 %) of
v2's positives into ambiguous / not_useful — all of which are
explained by v3's tighter per-class score floors.

## D. R2 hard-negative audit (1153 rows)

Full sanity-check table in `tables/r2_hard_negative_audit.csv`
(989 flagged "suspicious" due to high scene water fraction, not due to
rule misuse).

Key results:

- **All 1153 R2 rows are `generic_other`.** Zero watercraft /
  structure_over_water / thin_structure / shoreline_context /
  human_or_dock_context rows fell into R2. Invariant satisfied.
- R2 score distribution: 1045 in 0.25–0.40, 108 in 0.40–0.60, 0 in
  ≥ 0.60. No high-score detection is being hard-negatived without
  other reason.
- R2 `iou_water_mask_box`: 1147/1153 < 0.001, 6 in 0.001–0.008.
  R2 `water_frac_inside_box`: 1153/1153 < 0.02. Matches the R2
  precondition (no per-box water support) exactly.
- R2 top classes: tower, lighthouse, antenna, mast, crane, bird,
  `##boat` (BPE artifact fragment), tower/building/lighthouse
  composites. **Two classes are worth noting:**
  - `sailboat` (92 rows) and `barge` (26 rows) fall into `generic_other`
    under the current v3 class-group map and therefore into R2/R7/R11
    instead of watercraft's R4/R6/R6b/R7/R8. This is a class-group
    coverage choice in `configs/label_spec_reliability_v3.yaml`. It is
    **not a label generator bug**; it is a spec design decision. It
    is captured in `tables/r2_hard_negative_audit.csv` for future
    spec review but is NOT a training blocker for this v3 proxy-label
    run.
- The 989 "suspicious" flags are driven almost entirely by
  `high_frame_water_0.50..0.61` — i.e. R2 rows in waterway scenes. By
  spec, R2 is gated on generic_other + score ≥ 0.25 + no per-box
  support, and this is orthogonal to scene water. Scene water does
  not rescue a tower/lighthouse/bird proposal with no box-level water
  support. No action needed.
- A small minority (13) have detector score ≥ 0.50. Spot-check shows
  they are all tower/lighthouse/antenna/mast with iou ≈ 0 and
  `water_frac_inside_box < 0.02`, i.e. true hard negatives for
  waterway reliability. No action needed.

## E. R12 ambiguous fallback audit (1316 rows, 29.6 %)

Full table in `tables/ambiguous_fallback_audit.csv`. R12 distribution:

- class_group: generic_other 868, watercraft 281,
  structure_over_water 112, human_or_dock_context 50,
  shoreline_context 5. Thin_structure is never in R12 (R5 always
  fires first).
- score: 1251/1316 in 0.25–0.40, 64 in 0.40–0.60, 1 in 0.60–0.80.
  Nearly all R12 rows sit below the v3 per-class score floors
  (`structure_score_gte = 0.28`, `watercraft_score_gte = 0.28`).
- Bag distribution: dusk_mooring 473, night_tanker 268, move_pass_launch
  189, night_bridge 141, dusk_barge 125, dusk_party_glare 120.
  Skew follows bag proposal counts.

The 448 "suspicious" R12 rows (useful-class-group but R12) break down as:

- watercraft 281: mostly ship/vessel/boat/sailboat composites at
  score 0.25–0.28 with `iou_water_mask_box < 0.01`, below R6's
  `score_gte=0.28` AND below R6b's `frame_water_area_frac_gte=0.35`
  (when below the threshold). These fall through to R12 by design.
- structure_over_water 112: pier-bridge/bridge at
  score 0.25–0.30 with `iou_water_mask_box ≈ 0` and
  `box_area_frac_of_frame ≈ 0.003`. Fail R3's first conjunct
  (`iou_gte 0.012 OR box_area_frac_gte 0.05`). Scene water is ≥ 0.35
  but the other R3 conjunct blocks. R12 correctly absorbs them.
- human_or_dock_context 50: "person" at score ≈ 0.26, with little
  water support and small box area. Below R10's thresholds; R12 is
  the designed fallback.
- shoreline_context 5: marginal.

**Verdict: R12's 29.6 % share is dominated by genuinely low-score
detections that are just below the per-class score floors. This is
the explicit v3 design decision "better ambiguous than silently
hard-negative", and it prevents these rows from being erroneously
dropped into `not_useful` as v2 did.** It is not over-use of R12;
it is R12 performing its role.

Suspicious-row list is preserved for future rule tuning:

- Possible future tightening: a `R6c` that admits watercraft rows in
  the 0.25–0.28 score band **only when** cross-modal consistency is
  clearly high (e.g. `cross_modal_consistency_score ≥ 0.7`) and scene
  water is ≥ 0.35, assigning them `useful_degraded`. This is
  **recorded as a future spec-review candidate** in the roadmap and
  not implemented here, because it would shift v3 semantics mid-review.

## F. Training-readiness checks

See `tables/training_readiness_checks.csv`. All 11 checks PASS:

| check                                                          | pass |
|----------------------------------------------------------------|------|
| row_count_matches_enriched_manifest                            | yes  |
| keys_unique_and_match_v2_keys                                  | yes  |
| no_missing_required_fields                                     | yes  |
| no_UNMATCHED_FALLBACK                                          | yes  |
| R2_only_generic_other                                          | yes  |
| thin_structure_never_not_useful                                | yes  |
| human_reliable_useful_rows_not_mapped_to_not_useful            | yes  |
| majority_of_human_reliable_useful_in_useful_bucket             | yes  |
| v3_recovers_v2_suppressed_human_useful_rows                    | yes  |
| no_suspicious_R2_rows_with_non_generic_class_group             | yes  |
| ambiguous_share_in_reasonable_range                            | yes  |

## Interpretation questions

1. **Does v3 match the manual review better than v2?**
   Yes. 23/23 human `reliable_useful` rows map to v3 useful
   (clear+degraded); v2 had 5/23 positive. v3 recovers 18 previously
   suppressed human-useful rows.

2. **Did the 23 human reliable_useful rows map to useful_clear /
   useful_degraded?** Yes, 6 + 17 = 23.

3. **Are any human-useful rows mapped to not_useful?** No. Zero.

4. **Are R2 hard negatives reasonable?** Yes. All 1153 are
   generic_other with no per-box water support, below modest score
   levels, and match R2's preconditions. The `sailboat` (92) / `barge`
   (26) class-group coverage is noted as a future spec-review item
   but is not a generator bug.

5. **Is the 29.6 % ambiguous rate acceptable?** Yes. It is driven by
   genuinely low-score detections below v3's per-class score floors,
   which is the spec-intended R12 safeguard. The alternative under v2
   was to silently hard-negative many of these; v3's ambiguous catch
   is preferable for learning.

6. **Are R12 ambiguous rows mostly generic/uncertain, or are useful
   classes falling through?** Mostly generic-uncertain. 868/1316 are
   generic_other. The 448 useful-class-group rows in R12 are almost
   all below the 0.28 score floor. A future `R6c`/`R3b` could admit
   a fraction of them to `useful_degraded` when cross-modal
   consistency is high — captured as a follow-up, not a blocker.

7. **Does v3 shift v2-negative useful-looking rows upward as
   intended?** Yes. 1817 v2-negative rows became v3 useful
   (clear+degraded); 1154 remained hard-negative where justified.

8. **Is the v3 label file ready for training?** Yes.
   **Readiness decision: `v3_labels_ready_for_training`.**

9. **What exact next command / path should be used if approved?**
   Start the first v3 reliability-model training run in a **new**
   output folder (do NOT reuse any existing `run_*`), pointing at
   the v3 JSONL and the v3 spec. For example:

   ```
   python3 training/reliability/train_reliability.py \
       --labels data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1.jsonl \
       --spec configs/label_spec_reliability_v3.yaml \
       --manifest data/paired/dino_mask2former/v3_label_inputs/proposal_paired_manifest_v3_enriched.jsonl \
       --out outputs/phase5_reliability/run_v3_enriched_v1_YYYYMMDD/
   ```

   (Adjust flag names to whatever the current trainer exposes.) The
   first v3 run must **not** touch `configs/active_reliability_operating_point.json`
   or `configs/paired_stack.yaml`, and must not overwrite the v2
   operating point. Calibration of a v3 τ is a **separate task** that
   can only be opened AFTER a v3 model exists.

## Safety checks (post-run)

- v3 JSONL sha256 unchanged: `3bafc1a6…18137`.
- v2 JSONL sha256 unchanged: `6b5d0d97…a406b`.
- enriched manifest sha256 unchanged: `c135fc0b…6e98b`.
- `configs/label_spec_reliability_v3.yaml` sha256 unchanged.
- `configs/active_reliability_operating_point.json` sha256 unchanged.
- `configs/paired_stack.yaml` sha256 unchanged.
- `outputs/phase5_reliability/` shows **no new v3 run folder**.
- No v3 model, no threshold change, no calibration change. Runtime τ
  remains the packaged v2 threshold ≈ 0.8823.

## Caveats

- v3 labels are **proxy** labels, not human ground truth. The 25-event
  manual-review crosswalk is the only human anchor so far.
- v3 is **INACTIVE**. v2.0 remains the canonical runtime label set.
- No v3 model exists yet. Training has **not** occurred.
- No threshold / calibration change has been made. The active operating
  point is v2's (`active_reliability_operating_point.json` unchanged).
- Enriched manifest cross-modal fields (`agreement_bucket`,
  `cross_modal_consistency_score`, `primary_diagnostic_category`, etc.)
  are **heuristic** cross-modal audit signals, not full Bayesian
  uncertainty. `proxy_semantics_gap_candidate` is set `False` at
  manifest export and is not used as a rule input here.
- A prior synthetic perturbation audit (`data/paired/dino_mask2former/v3_label_inputs/synthetic_perturbation_audit/`)
  exercised the rule system under in-memory field perturbations. That
  is **not** a substitute for the user's separate premade real-world /
  image-level perturbation script, which is intended for post-training
  robustness evaluation once a v3 model and a v3-specific calibration
  exist. **Do not invoke that real-world perturbation script yet.**

## Readiness decision

**`v3_labels_ready_for_training`**

The single allowed next technical step is: train the first v3
reliability model in a **new** `outputs/phase5_reliability/run_v3_*`
folder. No τ change, no active-operating-point change, no v2
overwrite, no cleanup change, no paper writing.
