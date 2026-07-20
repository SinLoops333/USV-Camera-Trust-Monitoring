# v3 failure review — REVIEW_GUIDE.md

This packet supports a **targeted diagnostic** review of the inactive v3
six-bag benchmark (`test/run_v3_inactive_sixbag_benchmark_20260420/`). v3 was
found to be **systemically over-permissive**: it accepts scene clutter
(rope, bridge, cranes, antennas, buildings, person) and rejects watercraft
(tugboat, sailboat, barge, ferry, ship). This review is meant to tell us
**what kind of fix v3 needs** — labels, features, class grouping, hard
negatives, or training objective.

## A. Main question for every event

> "Should this detection/context **increase confidence** in the USV camera
> perception system for navigation / trust?"

## B. Important clarification — this is NOT strict class-accuracy labeling

We are **not** evaluating detector classification accuracy. Don't obsess
over the exact class name. Judge:

- **usefulness** for USV trust,
- whether the **class label is good enough or misleading**,
- whether the **detection and segmentation support each other**,
- whether v3 is **accepting clutter** or **rejecting useful watercraft**.

A class name can be:
- technically correct (`class_correct`),
- off but semantically close for trust (`class_close_enough`),
- wrong, but the object/context is still useful for maritime trust (`class_wrong_but_context_useful`),
- wrong and **misleads** the trust decision (`class_wrong_and_misleading`),
- irrelevant (`class_not_important`), or
- unclear (`unsure_class`).

The main label (`reviewer_trust_label`) stays on trust usefulness. The
class-label field captures the class-name issue separately, so future v3/v4
work can decide whether detector class matters as a feature / grouping cue.

## C. Reviewer-trust-label definitions

- **useful_clear** — detection/context clearly helps USV perception trust;
  object/context is useful and visually understandable; segmentation/
  detection are good enough.
- **useful_degraded** — useful, but degraded by night/glare/reflection/blur/
  partial segmentation/bad box; should lower trust somewhat but is NOT a
  hard negative.
- **ambiguous** — plausible but uncertain; you can see why the system picked
  it, but it is not clearly useful.
- **not_useful** — irrelevant, misleading, clutter, bad detection, duplicate,
  or should **not** increase trust.

## D. Class-label assessment definitions

- **class_correct** — predicted class looks basically right.
- **class_close_enough** — exact class may be wrong but semantically close
  enough for trust/context.
- **class_wrong_but_context_useful** — class name is wrong, but the
  object/context is still useful for maritime trust.
- **class_wrong_and_misleading** — class name/detection is misleading and
  contributes to bad trust behavior (e.g. a rope labeled as a boat, a crane
  labeled as a useful obstacle).
- **class_not_important** — exact class doesn't matter here.
- **unsure_class** — can't tell.

## E. What to look for

**False-positive clues** (v3 accepting clutter):
- crane / tower / antenna / mast / lighthouse accepted as reliable.
- generic background (rope, building) accepted.
- duplicate / nested boxes on the same structure.
- boxes on irrelevant structure.
- high v3 score on visually unhelpful clutter.

**False-negative clues** (v3 rejecting useful watercraft):
- boat / tugboat / ship / buoy / sailboat with low v3 score but visually
  useful.
- useful shoreline / waterline context with low v3 score.
- degraded but still useful night/glare scene.

**Detector / segmenter disagreement**:
- good box but bad water mask,
- good mask but bad/wrong box,
- box near the waterline with low IoU that may still be expected geometry.

## F. Don't worry about

- exact numeric scores (`prob_reliable`),
- exact target_value / label_rule id,
- perfect object taxonomy,
- any equations or calibration math.

## G. What matters

- Useful? Degraded-but-useful? Unsure? Not useful? **Why?**
- Is the class label right / close / wrong-but-useful / wrong-and-misleading?
- Which issue tags apply?

## H. Safety

This review does NOT change any active config, active threshold, or active
checkpoint. v3 remains INACTIVE. Runtime τ remains the packaged v2 value
(~0.8823). The user's premade real-world / image-level perturbation script
is reserved for LATER robustness testing, after v3 is fixed / calibrated
and passes a clean inactive bag evaluation.
