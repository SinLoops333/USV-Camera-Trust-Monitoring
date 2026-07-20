# Detection class-label usage notes

**Scope.** How predicted object class names from the detector branch
(Grounding DINO, today) are used in Phase 3 reliability labeling and review.

## TL;DR

- We are **not** measuring strict object classification accuracy.
- Predicted class names are used as **semantic / context cues** that feed
  class-conditioned reliability rules in `configs/label_spec_reliability_v{2,3}.yaml`
  and class-group summaries in diagnostic artifacts.
- For human review of the inactive v3 failure cases, reviewers judge
  **trust usefulness** first. The class name is captured as a separate,
  secondary `class_label_assessment` field with four useful states:
  `class_correct`, `class_close_enough`, `class_wrong_but_context_useful`,
  `class_wrong_and_misleading`, plus `class_not_important` and
  `unsure_class`.

## Why this distinction matters

The v3 six-bag benchmark (`test/run_v3_inactive_sixbag_benchmark_20260420/`)
shows v3 is **systemically over-permissive**: it accepts scene clutter
(rope / bridge / crane / antenna crane / person / pier bridge / some
buildings) and rejects watercraft (tugboat / sailboat / barge / ferry
yacht / tugboat ferry / ship). This is the **inverse** of useful-for-USV-navigation
behavior.

If we only asked "is the class name right?" we would miss cases where:

- the class is technically wrong (e.g. `antenna crane`) but the object is
  still useful maritime context (it is a real crane near a dock), so the
  detection still has trust value;
- the class is correct (e.g. `rope`) but the detection is a thin
  infrastructural artifact that should **not** raise trust;
- the class is wrong **and** the detection misleads the trust decision
  (e.g. a label floating between the watercraft lexicon and the structure
  lexicon on the same clutter).

The `class_label_assessment` axis captures this directly and feeds into
decisions about whether the v3 fix is:

- **label-rule** work (e.g. tighten v3 R2 / R4 behavior around
  scene-water + low water-IoU cases),
- **feature** work (e.g. add stronger class-group / shoreline features
  so watercraft are not suppressed by `water_frac` heuristics),
- **class grouping** work (e.g. collapse antenna/crane/mast variants into
  a single `thin_structure_above_water` context cue),
- **hard-negative / training-set** work (e.g. augment with labeled
  non-useful scene clutter so the model learns not to accept it),
- or **training-objective** work (e.g. balance the soft target more
  carefully between `useful_*` and `not_useful`).

## Where class names are used today

- **Label generator** (`training/labels/generate_reliability_labels.py`):
  class-group checks (`watercraft`, `shoreline_context`, `thin_structure`,
  `human_or_dock_context`, `structure_over_water`, `generic_other`) feed
  class-conditioned rules in the v2 / v3 label spec.
- **Offline evaluation** (`scripts/eval_v3_checkpoint_offline.py`):
  per-class and per-class-group score summaries.
- **Bag-level diagnostics**: per-`proposal_class_name` acceptance
  fractions in six-bag benchmark `summaries/aggregate_summary.json`.
- **Review packets** (`scripts/build_v3_failure_review_gui_packet.py`):
  class name is the primary field used to select scene-clutter and
  watercraft strata, but the reviewer's `class_label_assessment` is what
  drives fix-direction inference.

## What this means for future v3 / v4 work

- Do not over-fit to class-name perfection. If reviewers consistently mark
  cases `class_close_enough` or `class_wrong_but_context_useful`, the
  practical priority is the **label/feature/training** signal, not the
  detector's class taxonomy.
- Cases consistently marked `class_wrong_and_misleading` are candidates
  for either:
  - promotion of a safer class grouping in the label spec, **or**
  - a hard-negative entry in a future enriched manifest.
- Strict classification-accuracy benchmarking is explicitly **out of scope**
  for Phase 3 reliability.
