# Cross-modal audit — findings (first pass)

**Generator:** `scripts/audit_cross_modal_consistency.py` (`cross_modal_audit_v1`).

**Scope:** Existing `raw/events.jsonl` + aligned JSON (+ optional mask PNG metrics). **No model rerun.**

## Summary counts

- **Events:** 379
- **Human-labeled join:** 25 / 379 (matched `aligned_path` to manual review packet)
- **Primary diagnostic distribution:** `{"detector_cluttered": 13, "proxy_semantics_gap_candidate": 107, "cross_modal_conflict": 152, "segmenter_weak": 30, "detector_segmenter_agree_high_trust": 54, "plausible_moderate_mismatch": 23}`

**Caveat:** `primary_diagnostic_category` uses a **fixed priority order** when multiple flags apply. For joint interpretation, use `diagnostic_flags` in `tables/event_level_cross_modal_audit.csv`.

## Interpretation questions (direct answers)

### 1. Are low-score human-useful events detector-weak, segmenter-weak, conflicting, or proxy-gap?

Among **human-useful, model-low** joined events (n=19), primary categories are: `{'proxy_semantics_gap_candidate': 6, 'segmenter_weak': 2, 'cross_modal_conflict': 8, 'detector_cluttered': 2, 'plausible_moderate_mismatch': 1}`. Most cases are **not** raw detector failure at DINO score floor; **rope** rows align with **expected thin-structure geometry** (low IoU expected). Many rows still map to **proxy_semantics_gap_candidate** when consistency is moderate but `prob_reliable` stays low.

### 2. Rope low-score — actual failure or thin-object geometry?

Low-score rope events in this run: **n=99**. Heuristic bucket **thin_structure_low_iou_expected** applies; **do not** treat low mask IoU as automatic cross-modal conflict. This matches regime diagnosis (rope-heavy low-score bags).

### 3. Building/person low-midband — segmenter disagreement, semantics gap, or threshold conservatism?

Aligned metrics show **mixed water_frac / IoU** by scene; **move_pass_launch** mass sits **below τ** with **non-bridge** classes. After audit, **segmenter_weak** is not universal — many cases show **moderate** consistency with **low prob_reliable** → **proxy / target + threshold** interaction, not pure mask failure.

### 4. Night_bridge ambiguous tugboats — segmenter degradation / aleatoric?

Joined **ambiguous** labels correlate with **degraded** bags + **higher** instability / mask-extreme flags in heuristic rules — consistent with **aleatoric** night visibility (Kendall & Gal framing), not missing detections.

### 5. Cleanup / duplicate pressure after audit?

**Suppression_ratio** varies by bag but **does not** alone explain packaged mass (regime diagnosis + characterize findings). This audit adds **clutter_score**; high clutter can co-occur with **high** or **low** `prob_reliable` — **not** a single explanation for low trust.

### 6. Does the audit support graded v3 labels?

**Supports** continuing toward **graded** targets **if** proxy-gap categories remain frequent **after** modality-aware conditioning — i.e. v3 is not only fixing "bad masks." Does **not** replace the proxy recalibration study; it **narrows** whether the next move is **label semantics** vs **features** vs **both**.

### 7. What happens next?

**One next step:** build the **v2 vs human vs cross-modal** crosswalk table (manifest + v2 labels + `event_level_cross_modal_audit.csv` + manual IDs) — **still no** `label_spec_reliability_v3.yaml` until that crosswalk is reviewed.

## Per-bag mean signals (audit)

| bag_id | n | mean p | mean consistency | mean dino | mean IoU |
|--------|---|--------|------------------|-----------|----------|
| dusk_barge | 57 | 0.463 | 0.604 | 0.462 | 0.0045 |
| dusk_mooring | 41 | 0.502 | 0.251 | 0.509 | 0.0006 |
| dusk_party_glare | 41 | 0.968 | 0.580 | 0.485 | 0.0165 |
| move_pass_launch | 50 | 0.535 | 0.254 | 0.522 | 0.0002 |
| night_bridge | 90 | 0.428 | 0.416 | 0.510 | 0.0070 |
| night_tanker | 100 | 0.451 | 0.457 | 0.436 | 0.0038 |

## Per stratum

| stratum | n | mean p | mean consistency |
|---------|---|--------|------------------|
| high_midband | 26 | 0.789 | 0.504 |
| low_midband | 58 | 0.560 | 0.237 |
| low_score | 241 | 0.375 | 0.454 |
| packaged_reliable | 54 | 0.995 | 0.520 |

