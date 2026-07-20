# Manual regime review — findings (stratified packet, n=25)

## Source

- Labels: `../sheets/regime_review_label_sheet.csv` (complete).
- Machine-readable aggregation: `manual_review_summary.json`, `tables/*.csv`, `plots/*.png`.
- Generator: `scripts/aggregate_manual_regime_review.py`.

## Executive summary

Across **25** stratified events, the reviewer assigned **`reliable_useful` to 23** and **`ambiguous` to 2** (both night_bridge high-midband tugboats). **No** events were marked `not_reliable_or_not_useful`, `proxy_label_mismatch_suspected`, or `skip_defer`.

**Nineteen** of **23** `reliable_useful` judgments are **below the packaged runtime gate** (`prob_reliable < τ ≈ 0.8823` and not flagged reliable) — i.e. the active head would treat them as **not** packaged-reliable even though the human rates them **useful for maritime camera trust** in this review.

**By model score stratum** (same bands as regime diagnosis):

| Stratum | n | reliable_useful | ambiguous | Rate useful |
|---------|---|-----------------|-----------|-------------|
| packaged_reliable | 4 | 4 | 0 | 100% |
| high_midband | 7 | 5 | 2 | 71% useful, 29% ambiguous |
| low_midband | 6 | 6 | 0 | 100% |
| low_score | 8 | 8 | 0 | 100% |

So: **every** reviewed low-midband and low-score example was judged **reliable_useful**. Rope (6/6 reviewed), building (9/9), person (2/2), bridge/pier bridge (4/4) — all **useful** except the two ambiguous tugboat night cases.

## Overall label counts

| Label | Count |
|-------|------:|
| reliable_useful | 23 |
| ambiguous | 2 |

## By packet regime (prefix)

| Regime | reliable_useful | ambiguous |
|--------|----------------:|----------:|
| DPG_POS | 4 | 0 |
| NB_HI | 4 | 2 |
| MPL_LOW | 5 | 0 |
| DB_ROPE | 4 | 0 |
| NT_ROPE | 2 | 0 |
| NT_BLD | 2 | 0 |
| DM_TAIL | 2 | 0 |

## By stratum / bag / class

See `tables/labels_by_stratum.csv`, `labels_by_bag.csv`, `labels_by_class.csv`.

Notable: **tugboat** is the only class with **ambiguous** labels (2/4 tugboat rows in this packet). **Building** and **rope** are **all** `reliable_useful` in this sample.

## Human vs packaged runtime (“mismatch” list)

`manual_review_summary.json` lists **19** rows where `reviewer_label == reliable_useful` but **packaged runtime would say unreliable** (`prob_reliable < τ` and not `reliable`). That is **almost all** non–dusk_party_glare positives in this packet.

This is **not** a cleanup/detector failure pattern in this sample: reviewer notes praise detection/segmentation and cite **night visibility / glare / reflection** as reasons for **graded** trust concerns, not “no ships.”

---

## Interpretation questions

### 1. Does the manual review support the current packaged threshold behavior?

**Partially as “conservative,”** but **not** as a match to human maritime-usefulness in this sample. The calibrated gate **systematically excludes** many proposals the reviewer still considers **useful** (especially **low_score** and **low_midband**). That aligns with “conservative head” but **not** with “human would withhold trust at the same rate.”

### 2. Low-score rope/building — useless?

**No.** All **8** low-score rows (rope + building) are **`reliable_useful`**. Rope/building here are **not** “junk classes” to this reviewer.

### 3. Night_bridge high-midband — useful, ambiguous, or bad?

**Split:** **4/6** `reliable_useful`, **2/6** `ambiguous`. Notes point to **night segmentation / glare** and **expected** degradation — not “wrong object,” more **confidence grading**.

### 4. What does the issue look like?

| Hypothesis | Support in this n=25 sample |
|------------|-----------------------------|
| Threshold too strict | **Strong** for anything below τ — but **alone** cannot explain **compressed** low_score bands (~0.41–0.49) without a **policy** that accepts much lower probabilities at runtime (conflicts with validation-calibrated τ). |
| Proxy-label / target mismatch | **Strong** — human “useful for trust” ≠ current binary reliable at τ. |
| Missing feature representation | **Plausible** — not disproven; 14-D vector not visible in review, but symptoms match **miscalibrated target**. |
| Graded / degraded reliability | **Strong** in reviewer language (“decrease in trust,” reflection, night). |
| Cleanup / detector failure | **Weak** in this sample — notes emphasize **conditions**, not “no detection.” |

### 5. Is threshold adjustment alone sufficient?

**Unlikely.** Lowering τ would change **operating point** and trade validation metrics; it does **not** by itself encode **graded** night/glare behavior or relabel **rope/building** semantics. Many “useful” judgments sit in **low_score** with **narrow score bands** — a single scalar threshold is a blunt instrument.

### 6. Next project move (see project-control updates)

**Proxy-label recalibration study** (spec + evidence design, **no** v3 training yet) — see `PROJECT_STATE.md` / `roadmap.md`.

---

## Caveats

- **n=25**, single reviewer — directional, not population inference.
- **Stratified** toward regime extremes; not a random sample of all events.
- **Do not** treat this as license to change τ or retrain without a written plan tied to proxy spec.
