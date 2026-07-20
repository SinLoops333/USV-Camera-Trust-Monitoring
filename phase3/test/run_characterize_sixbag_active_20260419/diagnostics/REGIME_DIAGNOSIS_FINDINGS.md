# Regime diagnosis — six-bag characterize (`run_characterize_sixbag_active_20260419`)

## Purpose

The dense six-bag run documented **what** scores and strata look like per bag (`summary/CHARACTERIZE_SIXBAG_FINDINGS.md`). This diagnosis uses **per-event aligned JSON** (same paths as `events.jsonl`) to explain **why** regimes differ: score shape, DINO `class_name`, proposal cleanup, and recoverable context/geometry fields.

**Not in disk artifacts:** The **14-D fusion vector** is **not** stored inside aligned records for this run (`pair_meta` has cleanup stats only). Interpretation relies on proxy geometry fields in `aligned` + `context.summary`, not on replaying `fusion_head.py`.

**Strata** (machine definition matches `regime_diagnosis_summary.json`):

| Stratum | Rule |
|--------|------|
| packaged_reliable | `reliable == true` **or** `prob_reliable >= τ` (τ ≈ 0.8823032379150391) |
| high_midband | `reliable == false` **and** 0.65 ≤ `prob_reliable` < τ |
| low_midband | `reliable == false` **and** 0.5 ≤ `prob_reliable` < 0.65 |
| low_score | `prob_reliable` < 0.5 |

## Artifacts

| Path | Contents |
|------|----------|
| `regime_diagnosis_summary.json` | Quantiles, strata counts, top classes per stratum, bag-level cleanup vs score |
| `diagnostics_tables/*.csv` | Strata, classes, cleanup, feature means |
| `plots/*.png` | Histograms, stacked strata, suppression ratio, class bar, water/IoU by stratum |

**Generator:** `scripts/diagnose_characterize_sixbag_regimes.py`

---

## 1. Score distribution

| Bag | Shape (see `per_bag_score_quantiles` in JSON) |
|-----|-----------------------------------------------|
| **dusk_party_glare** | **Extreme upper mass:** q5 ≈ 0.79, median = **1.0** — almost no headroom below τ; failures are rare tails. |
| **dusk_barge** | **Tight band:** inter-quartile range ~0.45–0.45 — scores hover ~0.45 with q95 ≈ 0.53; **no** events reach high_midband in this window. |
| **night_tanker** | Same pattern: very tight ~0.41–0.49 with q95 ≈ 0.53 — **compressed below 0.65**. |
| **move_pass_launch** | Narrow band **entirely below τ:** q95 ≈ **0.63** — even “good” events cannot cross packaged threshold without a different calibration. |
| **night_bridge** | **Bimodal:** q25/q5 = 0 (many exact zeros) while q75/q95 reach **0.79–1.0** — mixes hard negatives/near-zeros with strong positives on the same bag. |
| **dusk_mooring** | Mostly compressed ~0.46–0.47 with a **long upper tail** (q95 ≈ 0.85) — rare high draws. |

**Takeaway:** “Weak bags” are not identical: **compression below 0.65** (barge, tanker, move_pass) vs **bimodal** (night_bridge) vs **saturated high** (party_glare).

---

## 2. Proposal classes (DINO `bbox.class_name`)

**Global top classes (all bags):** `rope`, `building`, `bridge`, `pier bridge`, … (see `class_distribution_by_bag.csv`).

**By stratum (global, all bags):**

| Stratum | Dominant classes |
|---------|------------------|
| packaged_reliable | **bridge** (~56%), **pier bridge** (~41%) |
| high_midband | **tugboat** (50%), **building** (31%), pier bridge (15%) |
| low_midband | **building** (71% of low_midband rows) |
| low_score | **rope** (41%), **building** (20%), **bridge** (17%) |

**Per-bag dominance:**

- **dusk_party_glare:** **pier bridge** (66%) + **bridge** (32%) — matches packaged stratum globally; this bag is almost entirely “bridge-like” proposals.
- **night_bridge:** **bridge** (64%) + tugboat + building — same semantic family as positives, but scores split (bimodal).
- **move_pass_launch:** **building** (36%) + **person** (30%) + cranes — harbor/urban; **not** the bridge-heavy mix of party_glare.
- **dusk_barge:** **rope** (75%) — rigging/mooring line proposals.
- **night_tanker:** **rope** (54%) + **building** (36%).
- **dusk_mooring:** **building** (78%).

**Takeaway:** Packaged positives are **not** “random classes” — they concentrate on **bridge / pier bridge**. **Rope** proposals dominate **low_score** globally and **dusk_barge** / **night_tanker** locally. That is strong evidence that **regime differences are partly class- and scene-driven**, not only noise.

---

## 3. Proposal cleanup

From `cleanup_stats_by_bag.csv` and `bag_level_cleanup_vs_score`:

| Bag | mean n_raw | mean suppression_ratio |
|-----|------------|-------------------------|
| dusk_mooring | ~22.4 | **0.033** (lowest) |
| move_pass_launch | ~21.9 | 0.076 |
| dusk_barge / party_glare | ~19–21 | ~0.14 |
| night_bridge | **~10.0** (lowest raw count) | ~0.18 |
| night_tanker | ~19.5 | **0.238** (highest) |

**dusk_party_glare** achieves high `prob_reliable` with **similar** suppression_ratio to **dusk_barge** (~0.14). **night_tanker** has the **highest** suppression and **zero** packaged positives.

**Takeaway:** **High cleanup volume does not imply low reliability** — it tracks **proposal clutter** (n_raw) and same-class duplication pressure. It does **not** explain party_glare vs tanker; those differ by **score distribution and class mix**, not by cleanup alone.

---

## 4. Context / geometry (from aligned JSON)

From `feature_summary_by_stratum.csv` (means over events with valid fields):

| Feature | packaged_reliable | high_midband | low_midband | low_score |
|---------|-------------------|-------------|-------------|-----------|
| mean `water_frac_inside_box` | **~0.03** | **~0.42** | ~0.12 | ~0.30 |
| mean `iou_water_mask_box` | ~0.012 | ~0.020 | ~0.002 | ~0.003 |
| mean `box_area_frac_of_frame` | **~0.35** | **~0.048** | ~0.016 | ~0.052 |

**Interpretation (cautious):**

- **Packaged-reliable** events tend to have **large** boxes on frame (`box_area_frac` high) and **low** water fraction **inside** the box — consistent with **large bridge structures** spanning the view, not small water-tight objects.
- **High_midband** rows show **higher** mean water_frac_inside_box and **smaller** box_area_frac — different geometry than the packaged cluster; **tugboat/building** semantics dominate this stratum.
- **Low_midband** is **building-heavy** with small boxes and low IoU — scores stuck between 0.5 and 0.65.

**Takeaway:** Recoverable geometry **separates strata** on average. That supports **context/geometry** as a real factor alongside class labels. Full 14-D vectors would require **instrumenting exports** / runtime — not present here.

---

## 5. Regime contrasts (A–D)

### A. dusk_party_glare (packaged-strong)

- **Classes:** pier bridge + bridge only (plus one ship).
- **Scores:** Saturated high; median 1.0.
- **Cleanup:** Typical suppression ratio; not exceptional.

**Why different:** Scene + prompt yield **stable bridge-like** proposals that match what the proxy and head treat as “reliable” at τ.

### B. night_bridge (high-midband-heavy)

- **Scores:** Bimodal (many **p≈0** plus highs) → large high_midband and packaged counts.
- **Classes:** bridge-led mix; **high_midband** stratum globally is **tugboat-heavy** (50% of high_midband events).
- **Geometry:** High-midband mean water_frac_inside_box **much higher** than packaged cluster.

**Why high-midband-heavy:** Many proposals sit **just below τ** with **0.65–p–τ** band full of **tugboat/building**-like boxes and **mixed** water geometry — **threshold conservatism** + **semantic mix**, not cleanup failure.

### C. move_pass_launch (low-midband-heavy)

- **Scores:** **Entire distribution below τ** (q95 ≈ 0.63).
- **Classes:** **building** + **person** + cranes — not bridge-dominated.

**Why low-midband-heavy:** The head **never** reaches the packaged gate here; mass stacks between 0.5 and 0.65 — **calibration / representation gap** for this regime relative to τ, plus **class mix** unlike party_glare.

### D. dusk_barge & night_tanker (zero packaged)

- **Scores:** Tight **narrow bands** entirely below 0.65 (mostly low_score + low_midband).
- **Classes:** **rope**-heavy (barge 75%, tanker 54%).
- **Cleanup:** Barge moderate; tanker **highest** suppression — still zero packaged.

**Why zero packaged:** **Rope** proposals + **compressed scores** → almost nothing crosses 0.65. This aligns with **proxy/threshold** behavior for non-bridge rigging classes, not a broken cleanup path.

---

## Interpretation questions (direct answers)

1. **What distinguishes dusk_party_glare?** Almost only **pier bridge / bridge** proposals and **saturated high** scores — same classes as global packaged stratum, unlike rope/building/person-heavy bags.

2. **Why is night_bridge high-midband-heavy?** **Bimodal scores** + many events in **0.65–τ** with **tugboat/building** mix and **higher water-in-box** than packaged bridge events — **borderline** under a conservative τ.

3. **Why is move_pass_launch low-midband-heavy?** **All scores < τ** (max ~0.63); dominant classes **building/person** — **no bridge-like** mass; scores cluster in **0.5–0.65**.

4. **Why zero packaged on dusk_barge & night_tanker?** **Rope-dominated** proposals and **tight sub-0.65 score bands** — never enter high_midband or packaged under current head+τ.

5. **Cleanup vs weak scores?** **Scene density / duplicate pressure** (n_raw, suppression_ratio) varies; **high suppression coexists** with strong scores (party_glare) and weak scores (tanker). **Not** the primary failure explanation.

6. **Failures tied to what?** **Strong evidence:** **proposal class** (bridge vs rope vs building/person) and **recoverable geometry** (water_frac, box area). **Threshold conservatism** explains mass below τ. **Proxy-label mismatch** is plausible for **rope** and **urban building/person** but **not proven** without human labels.

7. **Most evidence-backed next project move?** **Focused manual review of stratified regimes** (see below) — validates proxy and informs any recalibration or feature work.

---

## Recommended next technical step (exactly one)

**Focused manual review of stratified regimes** — sample events from:

- **night_bridge** high_midband (tugboat/building-heavy),
- **move_pass_launch** low_midband (building/person),
- **dusk_barge** / **night_tanker** low_score (**rope**),
- contrast **dusk_party_glare** packaged positives,

using existing overlays / aligned paths under `raw/ros_live_runtime/`. This grounds **proxy-label recalibration** vs **representation gaps** with human judgment **before** changing labels, features, or thresholds.

*(Paper-ready figures from this diagnosis are optional side products; the recommended step is **system evidence**, not writing.)*
