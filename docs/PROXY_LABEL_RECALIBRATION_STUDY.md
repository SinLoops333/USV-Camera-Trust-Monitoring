# Proxy-label recalibration study (decision artifact)

**Status:** Design / specification only. **No v3 labels generated. No retraining. No threshold or cleanup changes.**

**Last updated:** 2026-04-19.

**Evidence inputs:**

- Manual review aggregation: `test/run_characterize_sixbag_active_20260419/manual_regime_review_packet/analysis/MANUAL_REVIEW_FINDINGS.md`
- Regime diagnosis: `test/run_characterize_sixbag_active_20260419/diagnostics/REGIME_DIAGNOSIS_FINDINGS.md`
- v2 spec: `configs/label_spec_reliability_v2.yaml`
- v2 generator: `training/labels/generate_reliability_labels.py`
- v2 artifact schema (sample rows): `data/labels/reliability_proxy_v2_dino_mask2former.jsonl`

**Optional tables:** `docs/proxy_recalibration_study_tables/`

---

## 1. Current v2 proxy-label summary (from config + code)

### 1.1 What the generator consumes

Each training row comes from the **proposal paired manifest** with at least:

- `bag_id`, `frame_id`, `proposal_index`
- `score` — detector / proposal confidence (not the learned `prob_reliable`)
- `iou_water_mask_box` — overlap between proposal box and water segmentation
- `water_frac_inside_box` — fraction of box interior labeled as water

**Important:** v2 rules **do not** read `proposal_class_name` or any semantic class label. Bag identity enters only through **bag tiers**.

### 1.2 Bag tiers (`label_spec_reliability_v2.yaml`)

| Tier | Bags |
|------|------|
| **nominal** | `dusk_barge`, `dusk_mooring`, `move_pass_launch` |
| **degraded** | `dusk_party_glare`, `night_bridge`, `night_tanker` |

### 1.3 Rule pipeline (`_assign_proxy_label_v2`)

Evaluated in order; first match wins.

| Rule | Intent | Effect on `y_reliable` |
|------|--------|-------------------------|
| **R1** `hard_unreliable_score_lt` (0.15) | Very low detector score | **0** (hard negative) |
| **R2** `hard_unreliable_iou_lt` (0.008) **and** `hard_unreliable_water_frac_lt` (0.02) | Near-zero mask support and near-zero water in box | **0** |
| **R3** `reliable_score_gte` (0.28) **and** `reliable_iou_gte` (0.012) **and** `reliable_water_frac_gte` (0.22) | Joint “high consistency” | **1** (full-weight positive) |
| **R4** (*degraded tier only*) `degraded_unreliable_score_lt` (0.28) **and** `degraded_unreliable_iou_lt` (0.042) | Weak detector + weak IoU in glare/night bags | **0** |
| **R7** (*nominal tier only*) moderate path: score/wf/IoU bands with `iou < reliable_iou_gte` | Nominal-only bridge between hard negatives and R3 | **1** at weight **0.8** |
| **R5** `ambiguous_lean_reliable_*` | Modest IoU + score floor | **1** at weight **0.45** |
| **R6** default | Everything else | **0** at weight **0.45** |

Sample weights: positives **1.0**, negatives **1.0**, ambiguous-path **0.45** (and **0.8** for R7).

### 1.4 What v2 appears to reward

- **Joint** agreement: sufficiently high **detector score**, **mask IoU**, and **water fraction inside box** (R3).
- **Nominal** bags: an extra **moderate-reliability** path (R7) when IoU is below the R3 floor but water fill and score are strong — *but only in nominal tiers*.
- **Marginal** mask overlap with modest detector score (R5).

**Empirical correlate (regime diagnosis):** **Packaged runtime positives** (bridge / pier-bridge-heavy, large boxes, low water-in-box on average) align with “structure spanning the view,” not small rope-like geometry.

### 1.5 What v2 appears to penalize

- **Very low** detector score or **very low** IoU + **very low** water (R1/R2).
- **Degraded** bags: **paired** low score **and** low IoU (R4) — common when visibility is poor or objects are small.
- Anything that **fails** R3/R7/R5: falls to **R6** → `y_reliable = 0` with ambiguous weight.

**Classes / geometries likely suppressed (indirectly):**

- **Rope / rigging:** thin structures → **low `iou_water_mask_box`**; often miss R3’s IoU floor; may rely on R5 or fall to R6.
- **Building / person / tugboat** in **urban or night** scenes: **higher** `water_frac_inside_box` in high-midband (diagnosis) — different geometry from **bridge** positives; R3’s `water_frac >= 0.22` interacts with scene layout.
- **Degraded** bags without strong joint cues: R4 can force **negatives** even when a human would still find the proposal **useful but degraded**.

### 1.6 Strengths of v2

- Explicit **documentation** in YAML; reproducible `label_spec_sha256` on every row.
- **Tiering** acknowledges that night/glare bags should not get nominal-only shortcuts.
- **v1 → v2** intent (per YAML header): geometry thresholds tuned to real IoU distributions; R7 reduces “R6 collapse” on **nominal** bags.

### 1.7 Weaknesses exposed by evidence

- **No semantic channel:** maritime usefulness for **rope** vs **bridge** is not representable; the proxy is purely score + water-mask geometry + bag tier.
- **Binary target:** cannot express **graded** trust (clear vs degraded vs ambiguous).
- **Mismatch risk:** human reviewers consistently rated **low_score** and **low_midband** events as **useful** while the **learned head** at packaged τ often says **not reliable** — the training target (v2) and deployment policy (τ) together do not encode “useful but degraded.”

---

## 2. Evidence of mismatch (manual review + regimes)

### 2.1 Manual review (n = 25, single reviewer)

| Metric | Value |
|--------|------:|
| `reliable_useful` | 23 |
| `ambiguous` | 2 |
| `not_reliable_or_not_useful` | 0 |
| `reliable_useful` **below** packaged gate (`prob_reliable < τ` and not reliable) | **19 / 23** |

**By score stratum (same bands as diagnosis):**

| Stratum | n | Useful | Ambiguous |
|---------|---|--------|-----------|
| packaged_reliable | 4 | 4 | 0 |
| high_midband | 7 | 5 | 2 |
| low_midband | 6 | 6 | 0 |
| low_score | 8 | 8 | 0 |

**Implications:**

- **All** sampled **low_midband** and **low_score** events were judged **reliable_useful** — including **rope**, **building**, **person**.
- **Night / glare:** two **ambiguous** **tugboat** cases; four other night_bridge cases still **useful**. Reviewer language emphasizes **expected** degradation, not useless detections.

### 2.2 Regime diagnosis alignment

- **Packaged positives** cluster on **bridge / pier bridge**; **low_score** is **rope**-heavy globally; **move_pass** is **building/person** with **entire distribution below τ**.
- **Cleanup** is **not** the primary explanation for weak scores (high suppression coexists with strong scores on some bags).

### 2.3 Why threshold-only adjustment is insufficient

Lowering τ or retraining the **same** binary v2 target would:

1. **Conflate** “useful but degraded” with “clearly reliable” — reviewer explicitly separates glare/night effects from discard.
2. **Not fix** the **label definition**: v2 still lacks class-aware or graded semantics; many **human-useful** cases sit in **compressed score bands** (~0.41–0.63) where a single scalar policy cannot recover **meaning** without changing what positive supervision means.
3. **Risk validation integrity**: τ is tied to **precision–recall** policy on the **current** target; moving τ without changing labels trades errors in a **black-box** way relative to maritime usefulness.

---

## 3. Proposed semantic target (maritime camera trust)

We want the reliability system to approximate **operator-relevant** trust, not only **geometry–mask agreement**.

### 3.1 Four-way conceptual distinction

| Label | Meaning |
|-------|---------|
| **useful_clear** | Detection and segmentation support **confident** use for situational awareness; cues are consistent. |
| **useful_degraded** | Still **worth showing**: object/scene is right, but night, glare, reflection, or partial segmentation reduces confidence — **not** equivalent to “unreliable.” |
| **ambiguous** | Reviewer cannot commit: conflicting cues or severe limits; system should **not** treat as high-trust. |
| **not_useful** | Misleading, irrelevant, or unsupported — genuine **withhold** (rare in the n=25 stratified sample but required for completeness). |

**Maritime specifics:**

- **useful_degraded** must cover **night_bridge** / **night_tanker** where **detection is usable** but **segmentation** is incomplete due to darkness or reflection (reviewer notes).
- **Rope / building / person / boat-like** structures can be **useful** when **context** supports them — not automatically “low reliability” because `iou_water_mask_box` is small or water fraction is high in a harbor scene.
- **not_useful** should be reserved for **genuinely bad** evidence, not “challenging but informative” regimes.

CSV mirror: `docs/proxy_recalibration_study_tables/proposed_v3_label_semantics.csv`.

---

## 4. Possible v3 label design options

Summary table: `docs/proxy_recalibration_study_tables/v3_option_comparison.csv`.

### Option A — Binary v3 (revised rules, still 0/1)

- **Idea:** Keep `y_reliable ∈ {0,1}` but change thresholds / tier logic so **rope/building/person** and **degraded-but-informative** rows are not **systematically** negative when cues support maritime usefulness.
- **Pros:** Same BCE training path; simplest head.
- **Cons:** Still **no** graded semantics; risk of **over-positive** rope/building without careful negatives.
- **Effort / risk:** Low–medium / medium.
- **Runtime:** New checkpoint + **recalibrated τ** on validation; binary gate unchanged in shape.

### Option B — Graded / soft labels (recommended direction)

- **Idea:** Emit a **scalar target** in `[0,1]` (e.g. 1.0 / 0.7 / 0.4 / 0.0) from **rules + optional human seed rows**; train with **regression**, **soft BCE**, or **weighted** BCE toward soft targets.
- **Pros:** Aligns with reviewer language; **one head** can still drive a **binary** policy by mapping `prob > τ_eff` after calibration.
- **Cons:** Requires **objective** agreement (loss + mapping); slightly more bookkeeping than A.
- **Effort / risk:** Medium / medium.
- **Runtime:** **Preserve** packaged pattern: learn scalar, then **document** mapping to “accept / review / suppress” if needed later.

### Option C — Two-head model (deferred)

- **Idea:** Separate **usefulness** vs **degradation/uncertainty**.
- **Pros:** Expressive.
- **Cons:** Data, integration, evaluation burden; **out of scope** for the next implementation step.
- **Runtime:** Deferred.

---

## 5. Recommended direction

**Adopt Option B as the north star**, implemented **conservatively**:

1. **Specify** graded semantics in YAML (rule-first, human-seed second).
2. **Keep** a path to **binary runtime** by calibrating a **single** threshold (or two-tier policy) on the **new** validation curve — **after** labels exist, not in this document.
3. **Do not** jump to two heads until graded **single-head** is exercised on the **six-bag characterize reference**.

Option A remains a **fallback** if graded training is blocked, but it **cannot** encode **useful_degraded** without becoming a **proliferation** of ad-hoc binary rules.

---

## 6. Concrete v3 rule sketch (non-binding; not implemented)

**Goals:** Reduce systematic punishment of **maritime-relevant** classes and **degraded-but-informative** conditions; keep **bridge** successes stable.

**Sketch ideas:**

1. **Preserve** strong **bridge / pier bridge** positives where joint geometry matches (current R3 behavior roughly aligns with packaged cluster).
2. **Introduce class-conditional or class-group channels** in the **label spec** (parsed from manifest `class_name` when present): e.g. **rope** → allow **soft positive** when detector score ≥ floor and mask overlap is **low but expected** for thin structures; **building/person** in **nominal** harbor scenes → avoid treating moderate IoU as pure negative.
3. **Night / glare / reflection:** map to **useful_degraded** (soft ~0.7) when score is sufficient but R4-like pairs would have fired — **instead of** hard 0.
4. **Segmentation failure:** **down-weight** target rather than force 0.0 when the proposal still **anchors** a real object (reviewer: “decrease in trust”).
5. **Water overlap:** interpret **conditionally** — high `water_frac_inside_box` is **normal** for some **tugboat/building** geometries near water; **do not** reuse a single threshold across class groups without stratification.
6. **Full context:** combine **score + IoU + wf + class group + tier**; **no** single feature should dominate without cross-checks.

These are **design intents** for a future `label_spec_reliability_v3.yaml`, not active rules.

---

## 7. Validation plan (before any v3 implementation)

1. **Freeze** a **human-reviewed calibration seed** from the **25** labeled events (IDs already in `manual_regime_review_packet/`).
2. **Optionally** add **25–50** additional targeted labels keyed to **under-sampled** cells (e.g. more **not_useful** if they exist in manifests).
3. **Per-event crosswalk:** join each reviewed proposal to its **manifest row** and **existing v2** label; tabulate **v2 `y_reliable`** vs **human** label → quantify **where** v2 disagrees (expected: rope, night, building/person).
4. **Author** `configs/label_spec_reliability_v3.yaml` (spec only) with version string and **no** overwrite of v2 paths.
5. **Generate** v3 labels to a **new** JSONL filename (e.g. `reliability_proxy_v3_*.jsonl`) — **only after** spec approval; **never** overwrite `reliability_proxy_v2_dino_mask2former.jsonl`.
6. **Train** any new model in a **new** `outputs/` run_id folder; **compare** v2 vs v3 on **`test/run_characterize_sixbag_active_20260419/`** under identical protocol.
7. **Immutability:** preserve all **v2** artifacts and **existing** `test/run_*` bundles.

---

## 8. What NOT to do

- **Do not** lower **τ alone** and declare the problem solved.
- **Do not** retrain on **v2** again expecting the **human-usefulness gap** to disappear.
- **Do not** overwrite **v2** label files or delete evidence bundles.
- **Do not** change **packaged** `active_reliability_operating_point.json** until a **new** model + calibration study exists.
- **Do not** tune **proposal cleanup** to fix **proxy semantics** — cleanup addresses duplicate boxes, not label meaning.
- **Do not** treat **n=25** manual review as **population ground truth** — it is **directional**, stratified evidence.

---

## 9. Related artifacts

| Artifact | Role |
|----------|------|
| `manual_regime_review_packet/analysis/manual_review_summary.json` | Counts and mismatch list |
| `diagnostics/regime_diagnosis_summary.json` | Strata / class / geometry aggregates |
| `configs/label_spec_reliability_v2.yaml` | Active proxy rules |
| `training/labels/generate_reliability_labels.py` | Single supported label generator entry point |

---

## Document control

- **Active labels remain v2.0** until an approved v3 spec and **separate** label file are generated.
- This study **does not** change training code, thresholds, cleanup, or branches.

### Sequencing note (updated 2026-04-19)

The graded v3 **direction** in this document remains valid. **Steps (1) literature-backed cross-modal audit** and **(2) v2 vs human vs cross-modal crosswalk** are **complete** (see `cross_modal_audit/` and `v2_human_cross_modal_crosswalk/` under `test/run_characterize_sixbag_active_20260419/`). **Still do not:** generate v3 JSONL, retrain, or change τ or cleanup until deliberate approval.

**Remaining order:** (3) **Draft** `configs/label_spec_reliability_v3.yaml` (**spec only**; review before any implementation) → (4) generate v3 JSONL to a **new** filename only → (5) train in a **new** `outputs/` run folder only → (6) calibrate operating point separately → (7) compare v2 vs v3 on the canonical six-bag characterize run (`test/run_characterize_sixbag_active_20260419/`) under identical protocol.

### v3 spec draft (2026-04-19)

`configs/label_spec_reliability_v3.yaml` now exists as a **draft / inactive** specification (`status: draft_inactive`, `active: false`, `generator_support: not_implemented`). It encodes the Option B direction from §4–§6 of this study — graded `useful_clear / useful_degraded / ambiguous / not_useful` targets, class-conditioned rules (`structure_over_water / watercraft / thin_structure / shoreline_context / human_or_dock_context / generic_other`), a renamed `degraded_night_or_glare` scene tier, reserved slots for cross-modal audit features, and explicit runtime-frozen + v2-immutable blocks. A readonly schema check lives at `scripts/validate_label_spec_v3.py`. **This study's conclusions are unchanged**; the draft does **not** activate v3, generate JSONL, retrain, or move τ.

The spec was subsequently **pressure-tested** against the 25 reviewed crosswalk events (`test/run_characterize_sixbag_active_20260419/v3_spec_review/`) and then v3 **generator support was implemented in code** (`training/labels/generate_reliability_labels.py::assign_proxy_label_v3`; focused check `scripts/validate_v3_generator_on_reviewed_crosswalk.py` passes 25/25; artifacts `test/run_characterize_sixbag_active_20260419/v3_generator_support_review/`). **No v3 JSONL has been generated.** The generator's v3 write path refuses to overwrite v2 and enforces a `reliability_proxy_v3_*` output-filename prefix. This study's conclusions remain unchanged by the code step.

### Crosswalk result (2026-04-19)

**Evidence bridge:** `test/run_characterize_sixbag_active_20260419/v2_human_cross_modal_crosswalk/`. All **25** reviewed events attach to a v2 proxy row (**1** exact `(bag, proposal_index, score, IoU, wf)` match; **24** nearest-neighbor offline manifest match — **do not** over-interpret v2 sign when `nearest_manifest_distance` is large). Among **23** human `reliable_useful`, **18** matched **v2 negative** vs **5** **v2 positive**, supporting **target semantics** change (graded/soft) in addition to any **head** calibration. **Next:** draft **v3 label spec YAML** (spec only), not label generation.
