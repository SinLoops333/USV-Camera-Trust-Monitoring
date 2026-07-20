# v3 label-generator SUPPORT — implementation + review findings

**Status:** Code-support step only. v3 spec remains `status: draft_inactive`,
`active: false`. **No v3 JSONL has been written.** v2 labels, packaged
operating point, cleanup knobs, and the active checkpoint are all
untouched.

**Scope of this task:**
1. Add a v3 rule dispatch to `training/labels/generate_reliability_labels.py`
   while preserving v1/v2 behaviour unchanged.
2. Honor v3's `missing_field_policy` for reserved cross-modal fields.
3. Add a safe dry-run / preview CLI (`--dry-run`, `--limit`, `--spec`).
4. Verify with a focused validator against the 25 reviewed crosswalk rows.
5. Do NOT generate any v3 JSONL, do NOT retrain, do NOT touch the
   runtime operating point.

---

## 1. Inputs

- `configs/label_spec_reliability_v2.yaml` (read for backward-compat
  reference).
- `configs/label_spec_reliability_v3.yaml` (post-edit, 13 rules).
- `scripts/validate_label_spec_v3.py`.
- `training/labels/generate_reliability_labels.py` (modified; see §2).
- `docs/PROXY_LABEL_RECALIBRATION_STUDY.md`,
  `docs/CROSS_MODAL_CONSISTENCY_LITERATURE_AND_AUDIT_PLAN.md`.
- `test/run_characterize_sixbag_active_20260419/v3_spec_review/V3_SPEC_REVIEW_FINDINGS.md`.
- `test/run_characterize_sixbag_active_20260419/v3_spec_review/tables/v3_rule_pressure_test.csv`.
- `test/run_characterize_sixbag_active_20260419/v3_spec_review/tables/v3_rule_recommendations.csv`.
- `data/paired/dino_mask2former/proposal_paired_manifest.jsonl` (read-only
  sample rows for dry-run preview).

---

## 2. Code changes

### Files changed / added

- **Modified:** `training/labels/generate_reliability_labels.py`.
  - New public function: `assign_proxy_label_v3(row, spec) -> dict`.
  - New helpers:
    - `_class_group_for_v3(class_name, spec)`
    - `_scene_tier_for_v3(bag_id, spec)`
    - `_get_numeric_signal`, `_get_string_signal`, `_get_bool_signal`
      (all return a sentinel for missing / NaN; never invent)
    - `_resolve_threshold`
    - `_eval_atomic_clause`, `_eval_clause_list`, `_eval_applies_when`,
      `_eval_downgrade_or_escalate`
    - `_v3_enrich_row_from_aligned` (reads `aligned_record_path` JSON to
      pull `frame_water_area_frac` and `box_area_frac_of_frame` into the
      flat row shape the evaluator expects; purely additive, no writes)
    - `_v3_check_required_fields` (per-row gate; refuses to invent)
    - `_run_v3_pipeline`, `_run_v1_v2_pipeline`, `_is_v3_spec`
  - New CLI flags: `--spec`, `--dry-run`, `--limit` (backward-compatible;
    default behaviour unchanged when none are used and the default spec
    is v2.x).
  - Hard refusal to overwrite v2 artifact or to write v3 labels to a
    filename that doesn't start with `reliability_proxy_v3_` (enforced
    in `_run_v3_pipeline`).

- **Added:** `scripts/validate_v3_generator_on_reviewed_crosswalk.py`.
  - Loads the v3 spec and `reviewed_event_crosswalk.csv`.
  - Converts each CSV row to the generator's expected shape.
  - Runs `assign_proxy_label_v3` and compares to a post-edit expected
    table encoded inline (25 rows; derived from
    `V3_SPEC_REVIEW_FINDINGS.md §2.6`). Rationale for encoding the
    expected table inside the script is documented in its docstring:
    `v3_rule_pressure_test.csv` holds **pre-edit** expectations, whereas
    the current spec encodes the post-edit rules.
  - Writes
    `test/run_characterize_sixbag_active_20260419/v3_generator_support_review/tables/v3_reviewed_crosswalk_generator_check.csv`.
  - Exits 0 on full match, 1 on mismatch.

### How v2 compatibility was preserved

- The `assign_proxy_label(row, spec)` public entry point and
  `_assign_proxy_label_v1` / `_assign_proxy_label_v2` are byte-for-byte
  behaviour-preserving: same rule order, same thresholds keys, same
  `(y, weight, fired, tier)` return shape.
- The CLI `main()` still defaults to
  `configs/phase5_reliability_train.yaml` → `label_spec_reliability_v2.yaml`
  → `data/labels/reliability_proxy_v2_dino_mask2former.jsonl` when no
  overrides are given and `--dry-run` is not passed.
- Dispatch between v1/v2 and v3 is decided only by the spec version
  string (`reliability_label_spec_version` starts with `"3."` → v3).
- v3 output filename is rejected unless it starts with
  `reliability_proxy_v3_`, and the v2 artifact path is explicitly banned
  from v3 writes. In dry-run mode, no path safety is needed because no
  write occurs.

### How missing reserved fields are handled

- `_get_numeric_signal` / `_get_string_signal` / `_get_bool_signal`
  return `V3_SENTINEL_MISSING` when the key is absent, `None`, or NaN.
- `_eval_atomic_clause` returns `None` (not False, not True) when a
  clause references a missing reserved field.
- `_eval_applies_when` treats `None` from an atomic in the main
  conjunction as "cannot confirm" → rule does not fire via that clause.
- `_eval_applies_when` treats `None` inside an `and_any_*` disjunction
  as "this branch skipped"; if ALL branches are `None` the disjunction
  fails (logged as `and_any_all_missing:…`), otherwise any resolved
  True is enough.
- The optional `prefer_cross_modal_if_available` + `or_*` pair (used by
  R5) is evaluated last and does NOT fail the rule if both branches are
  `None` — it's strictly an additional OR lane.
- `R5.downgrade_when.all`, `R8.downgrade_when.all`, and
  `R9.downgrade_when.any` use `_eval_downgrade_or_escalate` which
  returns False on missing-required-in-`all`, preserving the intent
  "don't silently downgrade when we can't confirm the downgrade
  conditions".
- Every missing / skipped field is recorded in the per-row
  `provenance.missing_fields_used_or_skipped` list and aggregated in
  the dry-run `missing_field_tokens` counter.

### How required fields are handled

- `_v3_check_required_fields` enumerates `spec.inputs.required_per_row`
  and checks each row. Missing / None / NaN → logged. The dry-run path
  tolerates missing required fields (counted in
  `n_rows_missing_required_fields`, row is skipped, no invention). The
  non-dry-run path **raises** a `RuntimeError` with the exact row
  index and field list, refusing to generate.

### Required-field reach into the paired manifest

The live `data/paired/dino_mask2former/proposal_paired_manifest.jsonl`
rows do NOT directly contain three of v3's required fields:
`proposal_class_name`, `frame_water_area_frac`, `box_area_frac_of_frame`.
All three are reachable from the manifest row's `aligned_record_path`:

- `proposal_class_name`  ← manifest row `class_name` (renamed).
- `box_area_frac_of_frame`  ← `aligned_record.aligned.feature_dict.box_area_frac_of_frame`.
- `frame_water_area_frac`  ← `aligned_record.context.summary.water_area_frac`.

`_v3_enrich_row_from_aligned` performs this mapping purely by reading
the existing on-disk JSON. It does not modify the manifest and it does
not synthesize values. If the aligned record is absent the enrichment
is a no-op and the required-field check surfaces the gap.

Reserved cross-modal fields (`cross_modal_consistency_score`,
`class_overlap_bucket`, `primary_diagnostic_category`,
`diagnostic_flags`, `cross_modal_conflict`, etc.) are still NOT present
in the paired manifest and are NOT added by this task. Rules that
depend on them skip those branches per `missing_field_policy`.

---

## 3. Validation / dry-run

### Commands run

```bash
python3 scripts/validate_label_spec_v3.py
python3 scripts/validate_v3_generator_on_reviewed_crosswalk.py
python3 training/labels/generate_reliability_labels.py \
    --spec configs/label_spec_reliability_v3.yaml --dry-run --limit 200
python3 training/labels/generate_reliability_labels.py --dry-run --limit 50   # v2 backward-compat
```

### Spec validator

`scripts/validate_label_spec_v3.py` → **exit 0**. 18/18 top-level keys,
status `draft_inactive`, `active: False`, 4 taxonomy levels, 13 rules
in `rule_order` all defined, 12 literature refs.

### Reviewed-crosswalk generator check

`scripts/validate_v3_generator_on_reviewed_crosswalk.py` → **exit 0**.

```
== v3 generator check on 25 reviewed rows ==
  matched : 25
  mismatch: 0
```

All 25 reviewed events produce the post-edit-expected
(target_level, rule_id) pair. This confirms the generator reproduces
the spec review's post-edit 25/25 prediction against the actual
per-event evidence.

Per-event table:
`tables/v3_reviewed_crosswalk_generator_check.csv` (25 rows).

### Live paired-manifest dry-run (first 200 rows, no write)

```
{
  "n_rows_processed": 200,
  "n_rows_missing_required_fields": 0,
  "target_level_hist": {"useful_clear": 8, "useful_degraded": 90, "ambiguous": 36, "not_useful": 66},
  "rules_fired_hist": {
    "R2_hard_not_useful_no_support": 66,
    "R5_thin_structure_low_iou_expected": 11,
    "R6_watercraft_useful": 8,
    "R6b_watercraft_nominal_context_degraded": 15,
    "R8_shoreline_context_plausible": 64,
    "R12_default_ambiguous": 36
  },
  "class_group_hist": {"structure_over_water": 5, "watercraft": 39,
                       "thin_structure": 11, "shoreline_context": 64,
                       "generic_other": 81},
  "scene_tier_hist": {"nominal": 200},
  "missing_field_tokens": {
    "reserved_missing:class_overlap_bucket": 11,
    "reserved_missing:cross_modal_consistency_score": 11,
    "reserved_missing:cross_modal_conflict": 64,
    "reserved_missing:primary_diagnostic_category": 36
  },
  "dry_run": true
}
```

Interpretation:

- Required-field enrichment from the aligned record works: 0/200 rows
  missing required fields (before enrichment 25/25 missing were
  reported, so the enrichment is doing what it must).
- Rule distribution is internally coherent: R2 fires on `generic_other`
  rows with no water support (66 of 81 `generic_other` → `not_useful`;
  the remaining 15 generic_other rows hit R12 ambiguous, meaning they
  have some water context).
- R6b fires on 15 nominal-tier watercraft rows (exactly the coverage
  hole the spec review identified).
- R8 fires on all 64 shoreline_context rows; no downgrade fires in this
  slice because `cross_modal_conflict` is a reserved missing field →
  the downgrade's conjunction short-circuits to False, preserving
  `useful_degraded`.
- Thin-structure rules hit 11/11 rope rows cleanly.
- 200/200 rows are in `nominal` scene tier because the first 200
  manifest rows all come from nominal bags (`dusk_mooring`,
  `move_pass_launch`). Full-manifest coverage will test degraded bags
  too.

### v2 backward-compat dry-run (first 50 rows, no write)

```
{"y_hist":{"1":3,"0":47},"bag_tier_hist":{"nominal":50},
 "rules_fired_hist":{"R2_hard_low_iou_and_water":36,"R3_high_consistency":1,
                     "R6_ambiguous_lean_unreliable":11,"R7_nominal_moderate":2},
 "dry_run": true}
```

Unchanged v2 behaviour. R1–R7 fire exactly as before.

### Any missing fields or caveats

- `unknown_clause:and_water_frac_lt` was reported on an intermediate
  run; fixed by normalizing `and_` / `or_` / `and_any_` prefixes on
  atomic clause keys before lookup in `_V3_CLAUSE_SPEC`. The current
  dry-run shows no `unknown_clause:*` tokens.
- Reserved cross-modal fields remain unavailable in the paired manifest.
  The generator correctly skips the optional branches that depend on
  them rather than failing.

---

## 4. Artifacts created

Under `test/run_characterize_sixbag_active_20260419/v3_generator_support_review/`:

- `V3_GENERATOR_SUPPORT_FINDINGS.md` — this document.
- `v3_generator_support_summary.json` — machine-readable summary
  (validator exit codes, generator-check counts, dry-run counts,
  files changed, readiness decision).
- `tables/v3_reviewed_crosswalk_generator_check.csv` — 25 rows, one
  per reviewed event: `review_id`, `bag_id`, `proposal_class_name`,
  `reviewer_label`, `expected_target_level`, `expected_rule`,
  `generated_target_level`, `generated_target_value`,
  `generated_rule`, `generated_rules_fired`, `class_group`,
  `scene_tier`, `match`, `missing_fields`.
- `tables/v3_dry_run_rule_counts.csv` — rule / class-group / scene-tier
  / missing-field counts from the 200-row dry-run on the live manifest
  (stacked by scope).

Under `scripts/`:

- `scripts/validate_v3_generator_on_reviewed_crosswalk.py` (new).

Under `training/labels/`:

- `training/labels/generate_reliability_labels.py` (modified).

---

## 5. Key questions (answered)

### Q1. Does v3 generator support preserve v2 behaviour?

**Yes.** `_assign_proxy_label_v1` / `_assign_proxy_label_v2` are
unchanged. The dispatcher `assign_proxy_label` still returns the same
4-tuple for v1/v2 specs. The CLI default (no flags) still runs the
active v2 pipeline end-to-end, and the v2 dry-run produces the same
rule distribution it produced before this change.

### Q2. Does the v3 assignment path reproduce the post-edit spec-review expectations on the 25 reviewed rows?

**Yes. 25/25 matched.** Both `target_level` and `rule_id` match the
post-edit expected table in
`scripts/validate_v3_generator_on_reviewed_crosswalk.py::POST_EDIT_EXPECTED`,
which is derived from `V3_SPEC_REVIEW_FINDINGS.md §2.6`.

### Q3. Which v3 rules fired on the 25 reviewed rows?

- `R3_structure_over_water_strong`: 4 (4 DPG bridges, all `useful_clear`).
- `R4_structure_over_water_night_degraded`: 3 (NB_HI tugboats, all
  `useful_degraded`).
- `R5_thin_structure_low_iou_expected`: 6 (all rope rows,
  `useful_degraded`).
- `R6b_watercraft_nominal_context_degraded`: 1 (DM_TAIL_01,
  `useful_degraded`).
- `R8_shoreline_context_plausible`: 9 (all shoreline buildings in the
  sample, `useful_degraded`; 0 downgrades because the scene-water
  guard holds).
- `R9_human_or_dock_context_harbor`: 2 (MPL_LOW person rows,
  `useful_degraded`).

Not fired (by design on this sample): R1, R2, R6, R7, R10, R11, R12.

### Q4. Were any required v3 fields missing from current manifest / aligned rows?

**On the live paired manifest, yes — but not after enrichment.** The
raw manifest row does not carry `proposal_class_name`,
`frame_water_area_frac`, or `box_area_frac_of_frame` at the top level.
`_v3_enrich_row_from_aligned` pulls them from the aligned record
(which the manifest already references via `aligned_record_path`).
Post-enrichment, the 200-row dry-run reports
`n_rows_missing_required_fields: 0`.

The reviewed crosswalk CSV already carries all required fields
directly, so no enrichment is needed there.

### Q5. Which reserved cross-modal fields are still unavailable?

On the live paired manifest, all 12 reserved fields listed in
`inputs.reserved_for_future_cross_modal` remain unavailable. The dry-run
surfaces the ones actually touched by firing rules:

- `class_overlap_bucket` — 11 R5 rope rows
- `cross_modal_consistency_score` — 11 R5 rope rows
- `cross_modal_conflict` — 64 R8 rows
- `primary_diagnostic_category` — 36 R12 rows (via R10's check)

These are produced by `scripts/audit_cross_modal_consistency.py` but
are not exported into the paired manifest today. The generator
correctly skips those optional branches; it does not invent values.

### Q6. Is v3 generator support ready for a future label JSONL generation task?

**Yes, subject to review.** The generator reproduces the post-edit
spec-review prediction on 25/25 reviewed events, handles missing
reserved fields per `missing_field_policy`, refuses to overwrite the
v2 artifact, refuses to write to a non-v3 filename, and preserves v2
behaviour. The implementation itself must still be reviewed before
any JSONL is written — that review is the next project step.

### Q7. What must be reviewed before generating v3 labels?

1. This `V3_GENERATOR_SUPPORT_FINDINGS.md` + summary JSON + the
   per-event crosswalk generator check (25/25).
2. The diff of `training/labels/generate_reliability_labels.py` — in
   particular the v3 clause evaluator (`_eval_atomic_clause`,
   `_eval_applies_when`) and the missing-field policy.
3. The decision about whether to run v3 generation with reserved
   cross-modal fields ABSENT (today's state — several branches skip)
   or to first extend the audit export to write those fields into the
   paired manifest so R5/R8/R10 can use them. This is the single
   upstream blocker for "full-strength" v3 labels, though the spec was
   explicitly designed to degrade gracefully without them.
4. The intended v3 output filename (must match
   `data/labels/reliability_proxy_v3_*.jsonl`).

---

## 6. What was NOT done

- No v3 label JSONL was created.
  `data/labels/reliability_proxy_v3_*.jsonl` does not exist.
- `data/labels/reliability_proxy_v2_dino_mask2former.jsonl` was not
  modified.
- No training was run. No new `outputs/phase5_reliability/run_*` folder
  was created for v3.
- `configs/active_reliability_operating_point.json` and the packaged
  threshold (~0.8823) were not changed.
- `configs/paired_stack.yaml` cleanup knobs were not changed.
- v3 `status` / `active` / `generator_support` fields in the spec were
  not flipped. The spec remains `draft_inactive / active: false /
  generator_support: not_implemented` — from the spec's point of view,
  v3 is still NOT active. The code is now *capable* of processing it;
  that is intentional and documented inline.

---

## 7. Readiness decision

**`generator_support_ready_for_label_generation_review`.**

Justification:

- Spec validator passes.
- Reviewed-crosswalk generator check passes 25/25 with the post-edit
  expected rule + level per event.
- Live dry-run on the paired manifest (first 200 rows) produces
  coherent distributions (R2 dominates generic_other, R5 hits all
  rope rows, R6b picks up the tugboat coverage hole, R8 fires on
  shoreline buildings without improper downgrades).
- v2 backward compatibility is preserved.
- All "don't do" constraints held: no JSONL written, no training, no
  operating-point / threshold / cleanup change.

---

## 8. Recommended next project step

Review this generator-support change (the four artifacts in
`test/run_characterize_sixbag_active_20260419/v3_generator_support_review/`,
the new validator `scripts/validate_v3_generator_on_reviewed_crosswalk.py`,
and the diff to `training/labels/generate_reliability_labels.py`), and
then — in a **separate, explicit task** — decide whether to either

(a) export the reserved cross-modal fields into the paired manifest
    first (so R5/R8/R10 can use them at full strength), OR
(b) generate a first v3 label JSONL now with reserved branches skipped
    via `missing_field_policy` and the filename
    `data/labels/reliability_proxy_v3_<descriptive-tag>.jsonl`,

with no training run created, no active-stack change, and no threshold
change during that step either.

---

## 9. Independent review gate — 2026-04-19

This section is an INDEPENDENT second-pass review of sections 1–8 above
(which were written by the implementing agent). It does not re-implement
anything; it re-runs the checks, re-verifies safety invariants, and
confirms scientific alignment with the uncertainty-aware fusion
literature. No JSONL generated, no training, no threshold / cleanup /
operating-point change.

### 9.1 Commands re-executed (fresh, this review)

1. `python3 scripts/validate_label_spec_v3.py` → **exit 0**. 18/18
   top-level keys, `status: draft_inactive`, `active: False`, 4
   taxonomy levels, 13 rules, 12 literature refs. Identical to the
   implementer's run.
2. `python3 scripts/validate_v3_generator_on_reviewed_crosswalk.py` →
   **exit 0**. `matched: 25, mismatch: 0`.
   `tables/v3_reviewed_crosswalk_generator_check.csv` regenerated
   byte-consistent.
3. `python3 training/labels/generate_reliability_labels.py --spec
   configs/label_spec_reliability_v3.yaml --dry-run --limit 200` →
   `dry_run: true`, `wrote_jsonl: false`,
   `label_spec_sha256: 3a362116b014de139b064422a69c300c2178a65f4c6289c54d1d2922115c62f4`
   (matches the sha recorded earlier), `n_rows_missing_required_fields:
   0`, `target_level_hist = {useful_clear:8, useful_degraded:90,
   ambiguous:36, not_useful:66}`, `rules_fired_hist`, `class_group_hist`,
   `scene_tier_hist`, `missing_field_tokens` all **identical** to the
   implementer's logged dry-run. This confirms determinism of the v3
   pipeline against the current live manifest.
4. `python3 training/labels/generate_reliability_labels.py --dry-run
   --limit 50` (v2 backward-compat) → `reliability_label_spec_version:
   2.0`, `label_spec_sha256: 085b2ade…`, `y_hist = {"1":3,"0":47}`,
   `rules_fired_hist = {R2:36, R3:1, R6:11, R7:2}`, `dry_run: true`,
   no JSONL written. Exactly the distribution the implementer reported.

### 9.2 Safety invariants (all verified this turn)

- `data/labels/reliability_proxy_v3_*.jsonl` — **does not exist**
  (`ls data/labels/ | grep -E '^reliability_proxy_v3_'` empty).
- `data/labels/reliability_proxy_v2_dino_mask2former.jsonl` — present,
  unchanged (sha256
  `6b5d0d9776b7a1828aa34fc7a29100a9779c0f473866939b4cadfbb6d6ba406b`).
- `data/labels/reliability_proxy_v2_dino_mask2former_report.json` —
  present, unchanged (sha256 `116f1bf2…`).
- `configs/active_reliability_operating_point.json` — unchanged; packaged
  τ ≈ 0.8823 still points at
  `outputs/phase5_reliability/run_interactfeat_v20_20260416/checkpoint_best_pr_auc.pt`.
- `configs/paired_stack.yaml` — unchanged; cleanup ON with the same
  knobs as `PROJECT_STATE.md` records.
- `outputs/phase5_reliability/` — 7 pre-existing run folders; **no new
  v3 run folder created** by this task. The active run
  `run_interactfeat_v20_20260416/` is untouched.
- `configs/label_spec_reliability_v3.yaml` — unchanged vs the implementer
  step (sha256 `3a362116…`); `status: draft_inactive`, `active: false`,
  `generator_support: not_implemented` (intentional — the spec-field
  value does not flip when only the generator CODE gains the capability).
- Output-filename policy in `_run_v3_pipeline` inspected: hard `raise
  RuntimeError` if target path equals
  `data/labels/reliability_proxy_v2_dino_mask2former.jsonl`; hard
  `raise RuntimeError` if basename does not start with
  `reliability_proxy_v3_`. Both paths are only reachable with a
  non-dry-run invocation + explicit `--out_jsonl`, which this task did
  not use.
- Required-field policy inspected: `_v3_check_required_fields` raises
  on missing required fields **only** outside `--dry-run`. The dry-run
  path records `n_rows_missing_required_fields` and skips, matching
  the spec's `missing_field_policy.never_invent_values: true`.

### 9.3 v2 compatibility — independent judgement

- Dispatch key: `_is_v3_spec(spec)` tests only
  `reliability_label_spec_version.startswith("3.")`. v2.x spec files
  never take the v3 branch.
- `assign_proxy_label(row, spec)` return shape
  `(y_reliable, sample_weight, rules_fired, bag_tier)` is preserved
  byte-for-byte; callers of the legacy API (trainers) cannot observe
  this change.
- v2 dry-run over 50 rows reproduced the same histogram the implementer
  recorded → no silent rule re-ordering / threshold drift.

### 9.4 Reviewed-crosswalk 25/25 — independent judgement

The validator's in-script `POST_EDIT_EXPECTED` table is traceable to
`test/run_characterize_sixbag_active_20260419/v3_spec_review/V3_SPEC_REVIEW_FINDINGS.md
§2.6`. The expectations encode post-edit rule assignments after the
four surgical edits (REC_01 scene-water OR branch in R3, REC_02 R8
downgrade guard, REC_03 R6b nominal-watercraft coverage, REC_04 R4
explicit segmenter-support disjunction). The 25/25 match is therefore a
meaningful end-to-end check of the v3 clause evaluator (class_group
mapping, scene_tier mapping, `and_any_*` disjunctions, `downgrade_when`
blocks, reserved-field tolerance) — not a tautology.

### 9.5 Required vs reserved fields — independent judgement

- All 9 `required_per_row` fields resolve for the first 200 live manifest
  rows after `_v3_enrich_row_from_aligned` pulls `class_name →
  proposal_class_name`, `feature_dict.box_area_frac_of_frame`, and
  `context.summary.water_area_frac → frame_water_area_frac` from the
  aligned-record JSON the manifest already points at. Enrichment is
  read-only (no writes to manifest, no invention).
- All 12 `reserved_for_future_cross_modal` fields are still absent from
  the live paired manifest. The dry-run surfaces four of them as
  `reserved_missing:*` tokens (`class_overlap_bucket`,
  `cross_modal_consistency_score`, `cross_modal_conflict`,
  `primary_diagnostic_category`), which is exactly the set of reserved
  fields the rules that fired touched. No rule fired spuriously on a
  missing reserved field; no rule refused to fire when evidence was
  sufficient through other branches.

### 9.6 Scientific alignment check (Feng et al. 2020 + added literature)

- **Original anchor — Feng et al. 2020 (uncertainty-aware multimodal
  fusion for detection).** The v3 spec + generator preserve the Phase 3
  mapping documented in `docs/CROSS_MODAL_CONSISTENCY_LITERATURE_AND_AUDIT_PLAN.md`:
  proposal branch (Grounding DINO) + context branch (Mask2Former) +
  proposal-conditioned reliability head, with **v3 labels encoding a
  graded usefulness target** as a maritime-camera analog of Feng's
  quality-aware fusion target. The v3 generator does NOT attempt
  runtime calibration in this step — that is deferred, consistent with
  the paper's separation of fusion target from runtime threshold.
- **Modality-quality-aware fusion (Feng2020, Lou2023).** v3 scene tiers
  (`nominal` vs `degraded_night_or_glare`) and the R4 / R7 degraded-tier
  rules encode "reduce target when the modality is degraded, don't
  force zero" — the key behaviour the paper's quality gates produce.
- **Cross-task / detection–segmentation consistency (Zamir2020,
  Yoo2025).** Reserved fields `cross_modal_consistency_score`,
  `class_overlap_bucket`, `primary_diagnostic_category` are the
  generator's hook for detector–segmenter agreement. Today they are
  skipped gracefully, so this is an **implemented interface, not yet an
  implemented signal**. That is honest and matches the spec's
  `reserved_for_future_cross_modal` declaration.
- **Aleatoric vs epistemic uncertainty (Kendall2015, KendallGal2017).**
  R4 / R7 rationale comments explicitly cite aleatoric (irreducible)
  uncertainty for night/glare. MC-dropout on the reliability head remains
  the only *runtime* uncertainty signal; v3 does not pretend otherwise.
- **Class-conditioned calibration (Kueppers2022, Cho2024).** v3
  class_groups (`structure_over_water`, `watercraft`, `thin_structure`,
  `shoreline_context`, `human_or_dock_context`, `generic_other`) are
  the conditioning axis. R2's restriction to `generic_other` + R5's
  "thin-structure low IoU is expected" are concrete instances of the
  class-conditioned-calibration insight from the literature.
- **Maritime/USV perception (Yao2023_WaterScenes, Ye2025,
  Kuechler2024).** Scene-water OR-branches (R3, R6b, R8, R9) ground
  "useful in a harbor/waterway context" in the maritime domain instead
  of penalising every low-IoU proposal.

Honesty checks:

- v3 is **not a full reproduction of Feng et al. 2020**. The spec does
  not produce detection-regression variance, class-logit variance, or
  fusion-posterior uncertainty. It produces a graded **usefulness target**
  for a future reliability-head retrain.
- v3 labels remain **proxy**, not human ground truth. The 25 reviewed
  rows are a strong directional signal, not a test set.
- Generator-support in code does **not** validate v3 runtime
  performance. That requires a new trained model on v3 labels and a
  fresh calibration step.

### 9.7 Review-gate readiness decision

**`generator_support_ready_for_v3_label_generation_task`.**

Justification (independent):

- Spec still `draft_inactive`; generator code only.
- Validator + reviewed-crosswalk + live dry-run all independently
  reproduce the implementer's results (same spec sha, same
  histograms, same missing-field tokens, same 25/25 match).
- v2 backward compatibility verified end-to-end at the API and CLI
  levels.
- All seven forbidden artifacts / changes are absent (no v3 JSONL, no
  v3 training folder, no operating-point / paired-stack /
  v2-JSONL / v2-JSONL-report mutation).
- `missing_field_policy` is implemented without invention; reserved
  fields skip gracefully; required fields either enrich from the
  aligned record or raise outside dry-run.
- Output-filename policy is enforced in code and matches the
  `immutability` block of the spec.

### 9.8 Recommended next project step (independent)

Exactly one next move: **decide reserved-field export vs skip-then-
generate** as a separate, explicit task. Pick either

(a) extend `scripts/audit_cross_modal_consistency.py` or a new export
    step so that the reserved cross-modal fields
    (`class_overlap_bucket`, `cross_modal_consistency_score`,
    `cross_modal_conflict`, `primary_diagnostic_category`, etc.) are
    written into the paired manifest, **then** run the v3 generator
    once to produce `data/labels/reliability_proxy_v3_<tag>.jsonl`; or

(b) run the v3 generator now with reserved branches gracefully
    skipped, producing `data/labels/reliability_proxy_v3_<tag>.jsonl`
    using only the required fields + enrichment; mark it as a
    "reserved-skipped" first cut and plan a second v3 JSONL later
    after reserved fields are exported.

Do **not** train, calibrate, change τ, change cleanup, or flip v3
active in either option.

### 9.9 Safety-checks table

Machine-readable summary of every check in this review:
`tables/v3_generator_safety_checks.csv`.
