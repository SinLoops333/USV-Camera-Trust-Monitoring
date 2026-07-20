# v3 proxy-label spec — pressure-test review findings

**Status:** Spec-only review. **v3 remains `status: draft_inactive`,
`active: false`, `generator_support: not_implemented`.** No label
generation, no training, no threshold / cleanup / active-config change.

**Scope:** Symbolic application of the v3 rule dispatch in
`configs/label_spec_reliability_v3.yaml` to the 25 reviewed events in
`../v2_human_cross_modal_crosswalk/tables/reviewed_event_crosswalk.csv`.
Does NOT execute the (not-yet-implemented) v3 generator.

**Inputs read**

- `configs/label_spec_reliability_v3.yaml` (draft v3 spec)
- `scripts/validate_label_spec_v3.py` (readonly schema check)
- `../v2_human_cross_modal_crosswalk/tables/reviewed_event_crosswalk.csv`
- `../v2_human_cross_modal_crosswalk/tables/recommended_v3_pressure_points.csv`
- `../v2_human_cross_modal_crosswalk/V2_HUMAN_CROSS_MODAL_CROSSWALK_FINDINGS.md`
- `../manual_regime_review_packet/analysis/MANUAL_REVIEW_FINDINGS.md`
- `../cross_modal_audit/tables/event_level_cross_modal_audit.csv`
- `../cross_modal_audit/CROSS_MODAL_AUDIT_FINDINGS.md`

---

## 1. Validator result

`python3 scripts/validate_label_spec_v3.py` — **exit 0**. All 18 top-level
keys present, status `draft_inactive`, active `False`, 4 taxonomy levels,
all rules in `rule_order` defined, 12 literature refs.

Post-edit rerun: **exit 0**, 13 rules (R6b added; see §4).

---

## 2. Event-level pressure test

Artifacts:

- `tables/v3_rule_pressure_test.csv` (25 rows; expected rule, target
  level, target value, agreement with human, concern).
- `tables/v3_rule_recommendations.csv` (8 recommendations; `edit_applied`
  column tracks what was committed into the spec).

### 2.1 Pre-edit summary (original v3 draft)

| Agreement with human | Count |
|----------------------|------:|
| aligned              | 16 |
| too_strict           | 9  |
| too_loose            | 0  |
| unresolved           | 0  |

**Too-strict clusters (pre-edit):**

- **4 shoreline_context downgrades that should not have fired**
  (NB_HI_04/05/06, NT_BLD_02, DM_TAIL_02, MPL_LOW_01/03/05): R8's
  downgrade triggered on `cross_modal_conflict=True` +
  `cross_modal_consistency<0.2` even when `frame_water_area_frac>=0.47`
  — clearly a harbor / waterway scene. Reviewer rated all 7 as
  `reliable_useful`.
- **2 glare-lit structure-over-water rows**: DPG_POS_01 and DPG_POS_04
  had `iou_water_mask_box=0`, `water_frac_inside_box=0`, but
  `frame_water_area_frac=0.58` and a clearly-correct bridge detection.
  R3's water-support OR branch did not accept `frame_water_area_frac`,
  so the row fell to R12 (default ambiguous).
- **1 nominal-tier watercraft with marginal geometry**: DM_TAIL_01
  (dusk_mooring tugboat) had `iou=0.0015`, `wf=0.017`, but
  `frame_water_area_frac=0.57`. R6 needed
  `iou>=0.01 OR wf>=0.3`; R4/R7 are degraded-tier only; row fell to R12.

### 2.2 By class

| class_group           | n | aligned | too_strict |
|-----------------------|---|--------:|-----------:|
| structure_over_water  | 4 | 2       | 2          |
| watercraft            | 4 | 3       | 1          |
| thin_structure        | 6 | 6       | 0          |
| shoreline_context     | 9 | 1       | 8          |
| human_or_dock_context | 2 | 2       | 0          |

Thin-structure handling (R5) is robust across all 6 rope rows. The
shoreline-downgrade pattern drives most disagreements.

### 2.3 By scene tier

| scene_tier                | n | aligned | too_strict |
|---------------------------|---|--------:|-----------:|
| nominal                   | 9 | 5       | 4          |
| degraded_night_or_glare   | 16 | 11      | 5          |

### 2.4 Rules that looked good (pre-edit)

- **R1 low-score floor.** Never fires on this sample (no score<0.15),
  matches v2 R1 behavior, preserves a hard negative where warranted.
- **R2 restricted to `generic_other`.** Prevents the v2 R2 collapse of
  buildings / rope into hard negatives.
- **R5 thin_structure_low_iou_expected.** Fires correctly on all 6 rope
  rows (4 dusk_barge nominal + 2 night_tanker degraded). `rule_too_loose`
  concern absent — downgrade_when guards catch marginal cases.
- **R9 human_or_dock_context_harbor.** Both MPL_LOW person rows get
  `useful_degraded` with no downgrade (primary_diagnostic_category is
  `detector_cluttered`, not `cross_modal_conflict`).
- **R10 escalation.** Does not over-escalate to `not_useful` in this
  sample (no `generic_other` rows).
- **R11 / R12 defaults.** R11 never fires (no generic_other); R12 catches
  coverage holes (3 pre-edit events) rather than being a silent hard
  negative.

### 2.5 Rules that looked risky (pre-edit → edited)

- **R3 water-support OR branch**: missing scene-water branch. Fixed by
  adding `frame_water_area_frac_gte: structure_scene_water_gte (0.35)`
  as a third OR alternative.
- **R4 `segmenter_support_gte`**: referenced a field that was not in
  `inputs.required_per_row` or `reserved_for_future_cross_modal`.
  Replaced with an explicit disjunction on `water_frac_inside_box`
  (>= 0.05) OR `frame_water_area_frac` (>= 0.20).
- **R8 downgrade_when**: too aggressive. Added
  `frame_water_area_frac < shoreline_downgrade_scene_water_lt (0.30)` so
  harbor / waterway scenes keep `useful_degraded`.
- **R6 coverage hole for nominal-tier watercraft**: added new rule
  `R6b_watercraft_nominal_context_degraded` (nominal tier, score floor,
  `frame_water_area_frac >= 0.35`) → `useful_degraded`.

### 2.6 Predicted post-edit outcome

After the four spec edits (REC_01, REC_02, REC_03, REC_04), the 9
too-strict rows resolve:

- DPG_POS_01 / DPG_POS_04 → R3 fires (scene-water OR branch) →
  `useful_clear`.
- NB_HI_04/05/06, MPL_LOW_01/03/05, NT_BLD_02, DM_TAIL_02 → R8 no longer
  downgrades (frame_water_area_frac ~ 0.47–0.61 ≥ 0.30) →
  `useful_degraded`.
- DM_TAIL_01 → R6b fires → `useful_degraded`.

**Predicted post-edit alignment: 25 / 25.** This is a symbolic
prediction. Confirmation requires the generator to actually be
implemented and to process the paired manifest, which is the NEXT
project step — not this one.

---

## 3. Key questions (answered)

### Q1. Does v3 map the 4 dusk_party_glare packaged positives to `useful_clear` or an appropriate high target?

- **Pre-edit:** 2 / 4 (DPG_POS_02, DPG_POS_03 via R3). DPG_POS_01 and
  DPG_POS_04 had IoU = 0 and fell to R12 ambiguous.
- **Post-edit:** 4 / 4. R3 now accepts `frame_water_area_frac >= 0.35`
  as a scene-water proxy, which covers glare-lit bridges where the
  mask does not overlap the box but the scene is clearly water.

### Q2. Does v3 handle night_bridge ambiguous tugboats as `useful_degraded` or `ambiguous` rather than hard negative?

**Yes.** NB_HI_01 and NB_HI_02 (both reviewer `ambiguous`) map to
`useful_degraded` via R4 (watercraft in `degraded_night_or_glare`,
score>=0.28, water support via wf=0.75–0.93). This is explicitly one of
the two acceptable targets per the task's Q-list. No hard-negative
target is emitted.

### Q3. Does v3 protect rope / thin_structure low-IoU cases from false hard negatives?

**Yes.** All 6 rope rows map to `useful_degraded` via R5 (6/6 aligned,
class_overlap_bucket matches `thin_structure_low_iou_expected`). R5's
`downgrade_to: ambiguous` only fires when detector is marginal AND
context is truly absent AND cross-modal consistency is low — none of the
6 rows meet that.

### Q4. Does v3 handle building / person low-midband cases with `useful_degraded` while preserving safeguards?

**Post-edit: yes.** Person rows (MPL_LOW_02/04) → R9 useful_degraded.
Building rows → R8 useful_degraded; the downgrade-to-ambiguous trigger
now requires `frame_water_area_frac<0.30` in addition to
`cross_modal_conflict` and low consistency. Safeguards preserved: a
confident inland building in a non-waterway scene would still downgrade,
and R11 still catches confident irrelevant-class detections in
non-waterway frames.

### Q5. Are the hard-negative rules still strong enough?

**Yes.** R1 (score<0.15), R2 (generic_other only, IoU=0 AND wf<0.02),
R10 escalation (cross_modal_conflict on generic_other in non-waterway
scenes), and R11 (confident-but-irrelevant in non-waterway) all remain.
The v3 edits did not weaken any hard-negative path; they restricted
incorrect-trigger cases on maritime-relevant classes.

### Q6. Are any classes missing from class groups?

**Not in the reviewed sample.** All 25 rows map cleanly to one of
`structure_over_water / watercraft / thin_structure / shoreline_context
/ human_or_dock_context`. Outside the sample, future v3 generation will
encounter additional DINO classes (e.g. `boat railing`, `mooring line`,
`antenna`, `barge`, `water`-prompt synonyms). The spec's
`unknown_class_policy: map_to_generic_other` handles these safely. When
v3 runs on the full manifest, a frequency-of-unknown-class check should
be logged and reviewed; no edit needed today.

### Q7. Are any rules impossible to implement with currently available manifest fields?

**Yes — partially.** The fields in
`inputs.required_per_row` (bag_id, frame_id, proposal_index,
proposal_class_name, score, iou_water_mask_box, water_frac_inside_box,
frame_water_area_frac, box_area_frac_of_frame) are all present in
`data/paired/dino_mask2former/aligned/records/*.json` today. The v3
generator CAN run using only these.

However, several rule branches condition on **reserved** cross-modal
fields (`cross_modal_consistency_score`, `class_overlap_bucket`,
`primary_diagnostic_category`, `diagnostic_flags`,
`cross_modal_conflict`). These are produced by
`scripts/audit_cross_modal_consistency.py` for live-event CSVs in
`cross_modal_audit/` but are **not** exported into the aligned-record
JSONs that the label generator consumes. Per the spec's
`missing_field_policy: treat_as_unknown_and_skip_rule`, the generator
must skip those branches when the field is absent.

### Q8. Which reserved cross-modal fields are required later but not available in the current label generator?

- `class_overlap_bucket`
- `agreement_bucket`
- `cross_modal_consistency_score`
- `cross_modal_uncertainty_score`
- `event_instability_score`
- `primary_diagnostic_category`
- `diagnostic_flags`
- `useful_degraded_scene`
- `cross_modal_conflict`
- `thin_structure_low_iou_expected`
- `proxy_semantics_gap_candidate`
- `nearest_manifest_distance`

None of these are currently in the paired manifest. They are produced by
the offline cross-modal audit only. For v3 generator support, the next
incremental step (after this review) is to extend the audit to write
these fields back into the paired manifest, or to have the generator
read the audit table in parallel. That export step is **separate from
this review** and is not part of the current task.

### Q9. Does the spec look ready for generator implementation, or does it need edits first?

**After the four applied edits (REC_01 / REC_02 / REC_03 / REC_04 +
input-field REC_06), yes.** The predicted post-edit alignment is 25/25
on the reviewed sample. Reserved cross-modal fields can be deferred via
the `missing_field_policy` path. The remaining "fix before implementation"
item is REC_07 (export audit fields into the paired manifest), which is
an upstream data-pipeline task and does not block initial generator
support as long as the generator honors `missing_field_policy`.

---

## 4. Spec edits applied (in-place, surgical)

Edits to `configs/label_spec_reliability_v3.yaml`:

1. **REC_06** — `inputs.required_per_row` gains `box_area_frac_of_frame`
   so R3's iou-OR-area branch is well-formed.
2. **REC_01** — `rule_thresholds` gains `structure_scene_water_gte: 0.35`
   and R3's `and_any_water_support` gains a
   `frame_water_area_frac_gte: structure_scene_water_gte` branch.
3. **REC_04** — R4's undefined `segmenter_support_gte` is replaced with
   an explicit `and_any_segmenter_support` disjunction on
   `water_frac_inside_box` (>= `structure_degraded_wf_min = 0.05`) OR
   `frame_water_area_frac` (>= `structure_degraded_scene_water_min =
   0.20`). Old `structure_degraded_min_segmenter_support` key removed.
4. **REC_02** — R8's `downgrade_when.all` gains
   `frame_water_area_frac_lt: shoreline_downgrade_scene_water_lt (0.30)`
   so harbor / waterway scenes keep `useful_degraded` even when the
   cross-modal audit flags a conflict.
5. **REC_03** — new rule `R6b_watercraft_nominal_context_degraded`
   inserted in `rule_order` between R6 and R7. Emits `useful_degraded`
   for nominal-tier watercraft with marginal per-box water support when
   `frame_water_area_frac >= 0.35`.

After edits: validator re-run, **exit 0**, 13 rules.

---

## 5. Remaining risks and caveats

- **Reserved cross-modal fields must be exported** into the paired
  manifest (or consumed in parallel by the generator) before several
  rule branches are effective. Until then, spec edits rely on the
  well-defined per-row fields.
- **Nearest-join uncertainty**. 8 / 25 reviewed rows have
  `nearest_manifest_distance >= 0.20` (max 1.135 on MPL_LOW_04). v2's
  attached `rules_fired` for those rows is directional, not ground
  truth. v3 live-exported manifests will avoid this issue; the spec
  reserves `sample_weights.nearest_join_uncertainty_downweight` but
  leaves it disabled until the generator consumes the field.
- **n = 25, single reviewer.** This review is directional, not
  population inference. The post-edit 25/25 alignment prediction does
  not prove v3 is correct on the full manifest; it only shows that the
  rule set is no longer systematically too strict on the evidence that
  motivated the spec.
- **No active-stack change.** Proposal branch (Grounding DINO), context
  branch (Mask2Former), cleanup, checkpoint, and τ ≈ 0.8823 remain
  untouched.

---

## 6. Readiness decision

**ready_for_generator_support** (after edits).

Justification:

- Pre-edit symbolic sweep found 9 / 25 too-strict disagreements, all
  tracing to 3 concrete rule bugs (R3 missing scene-water OR,
  R8 over-aggressive downgrade, R6 missing nominal-watercraft degraded
  path) + 1 undefined-term bug in R4.
- The four edits applied are small, directly justified by the reviewed
  evidence, and do not reopen any settled active-stack decision.
- Predicted post-edit alignment is 25 / 25 on the reviewed sample.
- Reserved cross-modal fields are gracefully skipped via
  `missing_field_policy`, so the spec can be implemented against the
  current paired-manifest schema.
- Schema validator is green.

**Next technical move:** implement v3 support in
`training/labels/generate_reliability_labels.py` — a new `_assign_proxy_label_v3`
dispatch that reads `target_taxonomy`, `class_groups`, and the
graded / class-conditioned rule set, honoring `missing_field_policy`
for reserved fields. That implementation itself must be reviewed
**before** any `data/labels/reliability_proxy_v3_*.jsonl` is written,
and before any training.

**Explicitly NOT the next step:** no label JSONL generation, no new
training run, no threshold / cleanup / active-config change, no paper
writing.
