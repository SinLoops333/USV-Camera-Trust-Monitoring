# Cross-modal consistency and uncertainty — literature basis and audit plan

**Status:** Literature + **completed** first-pass audit + **completed** v2–human–cross-modal crosswalk. **Still:** no v3 JSONL generation, no retraining, no threshold or cleanup changes until the v3 label spec is drafted and approved.

**Last updated:** 2026-04-19.

---

## Why measurement preceded blind v3 label design

The stratified manual review (`manual_regime_review_packet/analysis/MANUAL_REVIEW_FINDINGS.md`) and the **proxy-label recalibration study** (`docs/PROXY_LABEL_RECALIBRATION_STUDY.md`) together show a **semantic gap** between human maritime usefulness and binary proxy / packaged behavior. A graded v3 direction remains **plausible**, but implementing new labels **before** measuring **detector quality**, **segmenter quality**, and **cross-modal agreement** would have encoded **guesses** into the supervision target.

This doc adds a **literature-backed, measurement-first** layer. **Audit** and **crosswalk** artifacts now exist; **next** is drafting **`configs/label_spec_reliability_v3.yaml` as spec only** (after reviewing crosswalk findings — especially **`nearest_manifest_distance`**).

**Order of work (current):**

1. ~~**Literature-backed cross-modal consistency / uncertainty audit**~~ — **Done.** `scripts/audit_cross_modal_consistency.py`; outputs: `test/run_characterize_sixbag_active_20260419/cross_modal_audit/`.
2. ~~**v2 vs human vs cross-modal crosswalk**~~ — **Done.** `test/run_characterize_sixbag_active_20260419/v2_human_cross_modal_crosswalk/` (`scripts/build_v2_human_cross_modal_crosswalk.py`).
3. **Draft** `configs/label_spec_reliability_v3.yaml` (**spec only**; grounded in proxy study + audit + crosswalk).
4. *(Future, not current task)* Generate v3 labels to a **new** JSONL filename only.
5. *(Future)* Train in a **new** output folder only; calibrate operating point separately; compare on `test/run_characterize_sixbag_active_20260419/`.

The **proxy-label recalibration study** remains valid; see sequencing note in `docs/PROXY_LABEL_RECALIBRATION_STUDY.md`.

---

## How the literature supports this audit

Multi-modal perception work consistently argues that **fusion and downstream decisions should be conditional on per-modality quality and uncertainty**, not only on scalar confidences. **Cross-task consistency** provides a **training-free** signal when pixel-level ground truth is unavailable. For **maritime / water** domains, **segmentation quality and environmental diversity** motivate **uncertainty-aware** treatment of the context branch.

Below: **citation key**, **reference**, **method idea**, **borrow for this project**.

| Key | Reference | Core idea | What we borrow |
|-----|-----------|-----------|------------------|
| Feng2020 | Feng et al., 2020, *Leveraging Uncertainties for Deep Multi-modal Object Detection in Autonomous Driving*, arXiv:2002.00216 | Separate modality branches, regional fusion, uncertainty-aware decisions | **Anchor:** DINO proposal branch + Mask2Former context + alignment + **audited** reliability. |
| Lou2023 | Lou et al., 2023, *Uncertainty-Encoded Multi-Modal Fusion for Robust Object Detection in Autonomous Driving*, arXiv:2307.16121 | Fusion weights reflect **modality quality / uncertainty** | **Detector-side vs segmenter-side** metrics before trusting fused scores. |
| Cho2024 | Cho et al., 2024, *Cocoon: Robust Multi-Modal Perception with Uncertainty-Aware Sensor Fusion*, arXiv:2410.12592 | Object- and feature-level **heterogeneous** fusion | DINO boxes vs masks are **heterogeneous**; IoU alone is insufficient → **class-conditioned** agreement buckets. |
| Zamir2020 | Zamir et al., 2020, *Robust Learning Through Cross-Task Consistency*, CVPR / arXiv:2006.04096 | **Consistency energy** across tasks on one image as confidence / OOD signal | **Detector–segmenter consistency score** from geometry + mask support + **frame instability**. |
| Dong2014 | Dong et al., 2014, *Towards Unified Object Detection and Semantic Segmentation*, ECCV 2014 | Detection and segmentation have **complementary** failure modes; **consistency** helps ambiguous cases | Principled **scoring** of proposals vs segmentation, not only proxy labels. |
| Kendall2015 | Kendall et al., 2015, *Bayesian SegNet*, arXiv:1511.02680 | **Pixel-wise** segmentation uncertainty for decisions | **Mask-quality proxies** now (entropy/logits later); fragmentation / boundary metrics. |
| KendallGal2017 | Kendall & Gal, 2017, *What Uncertainties Do We Need…*, arXiv:1703.04977 | **Aleatoric** (data noise) vs **epistemic** (model) | **Night/glare/reflection** → aleatoric scene degradation; **systematic** class under-scoring → target/representation gap. |
| Kuechler2024 | Küchler et al., 2024, *Uncertainty estimates for semantic segmentation*, MVA | Aggregate pixel uncertainty to **segment-level** quality | **Connected components**, fragmentation, boundary density on water mask. |
| Yoo2025 | Yoo et al., 2025, *Automated Model Evaluation for Object Detection via Prediction Consistency and Reliability*, arXiv:2508.12082 | **Detection reliability** without GT via **consistency** among candidates / suppression | **n_raw**, **suppression_ratio**, clutter as **detector-side** reliability signals. |
| Kueppers2022 | Küppers et al., 2022, *Confidence Calibration for Object Detection and Segmentation*, arXiv:2202.12785 | Calibration depends on **spatial/shape** context, not scalar score alone | Condition audit on **class, box size, water overlap**. |
| Yao2023 | Yao et al., *WaterScenes*, arXiv:2307.06505 | **Maritime** multi-task setting; adverse conditions | Link **water segmentation**, **objects**, and **adverse lighting** in one narrative. |
| Ye2025 | Ye et al., 2025, *Bayesian deep learning … USV … uncertain marine environments*, Ocean Eng. | **USV** segmentation needs **uncertainty** | Segmenter branch must be **audited**, not assumed reliable. |

---

## Mapping literature to this system

| Literature concept | Our instantiation |
|--------------------|-------------------|
| Modality 1 | **Grounding DINO** proposals: `bbox.score`, `bbox.class_name`, cleanup stats, box geometry. |
| Modality 2 | **Mask2Former** water mask: `aligned` overlap metrics, `context.summary.water_area_frac`, mask PNG **geometry** (components, boundaries). |
| Fusion / alignment | **Regional** alignment fields: `water_frac_inside_box`, `iou_water_mask_box`, `water_frac_in_expanded_roi`. |
| Uncertainty | **Heuristic** `cross_modal_uncertainty_score`, **instability** scores; MC dropout on head is **separate** (unchanged). |
| Learned trust | **`prob_reliable`** from current checkpoint (read-only). |
| Human signal | **Stratified manual review** (n=25), not population GT. |
| Proxy target | **v2** rules (unchanged); audit tests **mismatch** vs **modality evidence**. |

---

## Proposed audit metrics (first pass)

Documented in `scripts/audit_cross_modal_consistency.py` and `cross_modal_audit_summary.json`.

- **Detector-side:** proposal score, class, `n_raw`, `n_kept`, `n_suppressed`, `suppression_ratio`, box area / center (normalized).
- **Segmenter-side:** `water_frac_inside_box`, `iou_water_mask_box`, `water_frac_in_expanded_roi`, `frame_water_area_frac`, mask file existence; from mask PNG (optional): **connected components**, **boundary density**, **fragmentation** proxy.
- **Cross-modal:** **class-conditioned overlap bucket** (e.g. rope → thin-structure expectation), **agreement bucket**, **consistency score** [0,1], **uncertainty score** [0,1].
- **Frame / regime:** **clutter** from raw proposals + suppression; **mask fragmentation**; **water_area extremes**; combined **instability** score.

---

## Proposed diagnostic categories (heuristic)

See script: `primary_diagnostic_category` + `diagnostic_flags`. Rules are **explicit** and **versioned** in code — refine in future iterations, not by hand-waving.

Examples:

- **thin_structure_low_iou_expected** for rope with low IoU but decent detector score → **not** automatic “conflict.”
- **both_good_model_low** / **proxy_semantics_gap_candidate** when modality-consistent evidence is moderate–high but **`prob_reliable`** is low.
- **segmenter_weak** / **useful_degraded_scene** when mask fragmentation or water extremes dominate.

---

## How the audit informs v3 later

- If **proxy_semantics_gap_candidate** and **both_good_model_low** dominate human-useful low-score rows → **target / representation** pressure for v3 (supports graded labels).
- If **segmenter_weak** or **cross_modal_conflict** dominate → prioritize **mask quality metrics**, **aleatoric** degradation, or **features** before relabeling.
- If **detector clutter** (Yoo-style) tracks low trust → **proposal path** narrative; still **not** a reason to tune cleanup for this question.

**Next technical step:** draft **`configs/label_spec_reliability_v3.yaml` (spec only)** using the proxy study, this doc, `cross_modal_audit/`, and `v2_human_cross_modal_crosswalk/` (join caveat: **`nearest_manifest_distance`** in `V2_HUMAN_CROSS_MODAL_CROSSWALK_FINDINGS.md`).

---

## Artifacts

| Path | Role |
|------|------|
| `test/run_characterize_sixbag_active_20260419/cross_modal_audit/cross_modal_audit_summary.json` | Machine-readable aggregates |
| `test/run_characterize_sixbag_active_20260419/cross_modal_audit/CROSS_MODAL_AUDIT_FINDINGS.md` | Interpretation + answers to audit questions |
| `scripts/audit_cross_modal_consistency.py` | Regenerable audit (existing run data only) |
| `test/run_characterize_sixbag_active_20260419/v2_human_cross_modal_crosswalk/crosswalk_summary.json` | Crosswalk aggregates |
| `test/run_characterize_sixbag_active_20260419/v2_human_cross_modal_crosswalk/V2_HUMAN_CROSS_MODAL_CROSSWALK_FINDINGS.md` | Human vs v2 vs cross-modal interpretation |
| `scripts/build_v2_human_cross_modal_crosswalk.py` | Crosswalk builder |
