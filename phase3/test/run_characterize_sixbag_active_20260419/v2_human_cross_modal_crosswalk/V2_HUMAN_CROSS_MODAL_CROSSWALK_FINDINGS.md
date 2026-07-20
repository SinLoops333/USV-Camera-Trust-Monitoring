# V2 vs human vs cross-modal crosswalk — findings

**Artifacts:** `tables/reviewed_event_crosswalk.csv`, `join_quality_report.csv`, `crosswalk_summary.json`, `scripts/build_v2_human_cross_modal_crosswalk.py`.

**Scope:** 25 stratified manual-review events. **Runtime** and **cross-modal audit** come from **live** `aligned_path` rows. **v2 proxy labels** are keyed by **offline** `proposal_paired_manifest` `(frame_id, proposal_index)`; live replay **rarely** matches exact `(score, IoU, water_frac)` → **24 / 25** joins use **nearest-neighbor** manifest row within the same `(bag_id, proposal_index)` (median distance **~0.049**, max **~1.135**). **1 / 25** is an **exact** v2 key match (`DPG_POS_03`).

**Interpret v2 `y_reliable` and `rules_fired` as directional** when `nearest_manifest_distance` is large: the attached offline `frame_id_manifest` may not be the same image as the live frame.

---

## 1. Join quality

| Metric | Value |
|--------|------:|
| Matched v2 label | **25 / 25** |
| Matched manifest | **25 / 25** |
| Exact signal match | **1** |
| Nearest-neighbor match | **24** |

---

## 2. Human vs v2 (reviewer `reliable_useful`, n=23)

| v2 `y_reliable` | Count |
|-----------------|------:|
| 1 (positive) | **5** |
| 0 (negative) | **18** |

So **most** human-“useful” picks in this packet align with **v2 negative** on the (nearest) offline row — consistent with the earlier story that **proxy geometry rules** often disagree with **maritime usefulness**.

---

## 3. By class (all 25 rows)

See `tables/v2_vs_human_by_class.csv`. Snapshot:

- **building (9):** all **v2 negative** in this sample (mostly **R2** / **R6** on nearest rows).
- **rope (6):** mix of v2 **positive (2)** and **negative (4)** — **R5/R6/R7** patterns vary.
- **tugboat (4):** **3** v2 **positive** (**R3**), **1** negative — ambiguous human rows land on **R3** positives at the nearest offline match.
- **person (2):** both v2 **negative** (**R6**).

---

## 4. Human useful + packaged low (model-low) vs v2 rules

For rows with **`human_useful_but_packaged_negative`** (19 cases), dominant **`rules_fired`** patterns include **`R2_hard_low_iou_and_water`**, **`R6_ambiguous_lean_unreliable`**, and **`R3_high_consistency`** (when nearest offline frame differs — see **NB_HI_03**).

**NB_HI_01 / NB_HI_02 (ambiguous tugboats):** nearest v2 shows **`R3_high_consistency`** with **`y_reliable=1`** — human **ambiguous** while v2 is **positive** on the matched offline row; live **`prob_reliable`** is still midband. This supports **graded / degraded** semantics (aleatoric night + segmentation), not a simple “v2 always negative.”

---

## 5. Cross-modal consistency vs mismatch

- Many **human-useful + packaged-negative** rows show **`cross_modal_conflict`** or **`segmenter_weak`** flags and **low** `cross_modal_consistency_score` for **building** boxes with **zero** IoU/water — consistent with **R2** firing on geometry.
- **Rope** rows often have **higher** consistency scores (**thin_structure** bucket) but **v2** can still be **0** → **proxy_semantics_gap** pressure.

---

## 6. Direct answers (interpretation questions)

1. **v2 match rate:** **25 / 25** with documented **exact vs nearest** split above.
2. **Human `reliable_useful` vs v2:** **5** positive, **18** negative (nearest join).
3. **Rope/building/person:** See §3; **buildings** uniformly v2-negative here; **rope** mixed; **person** negative.
4. **Rules on human-useful + model-low:** Mostly **R2**, **R6**, some **R5**; **night ambiguous** pairs align with **R3** on nearest row.
5. **Cross-modal consistent?** **Partially** — many low consistency + **R2**; rope can be **consistent** yet v2 **0**.
6. **Ambiguous tugboats v2-negative?** **No** — nearest match is **R3** + **`y_reliable=1`**; issue is **head calibration / graded target**, not “v2 forced negative” for those two IDs.
7. **Supports graded v3, binary v3, features, threshold-only?**
   - **Graded v3:** **Yes** — human **ambiguous** + **R3** positive + low packaged score; plus **human useful** + **R2** negatives on geometry.
   - **Binary v3 rule tweaks alone:** **Insufficient** — need **degraded** and **class-conditioned** semantics.
   - **Cross-modal / mask features in training:** **Plausible later**; audit already separates **thin rope** vs **building IoU collapse**.
   - **Threshold-only:** **No** — fails when **v2 positive** but head low (**NB_HI_03**) or **human useful** + **R2** negative.
8. **Next step:** See project-control docs — **author `configs/label_spec_reliability_v3.yaml` (spec only, no label generation)** after reviewing this folder, explicitly handling **nearest-join uncertainty** for any row with **large** `nearest_manifest_distance`.

---

## 7. Limitations

- **n = 25**, single reviewer.
- **Nearest join** ≠ ground-truth alignment of live to offline frames; prefer **exact** matches when available (only one here) or future **live-exported** manifest rows for exact keys.
