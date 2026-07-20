# Decision summary — detector bottleneck hypothesis (six-bag benchmark)

> **Update (2026-04-16):** Grounding DINO is now the **active** proposal branch (`configs/paired_stack.yaml`). See `docs/DECISION_PRIMARY_PROPOSAL_GROUNDING_DINO.md` for promotion rationale and manual-eval counts.

**Date:** 2026-04-15  
**Compared:** YOLO11 (`yolo11n`, conf 0.25) vs **offline** Grounding DINO tiny + maritime text prompt (see `experiments/detector_coverage_diagnostic/`).  
**Frames:** 240 (paired manifest).

---

## A. Is the detector bottleneck hypothesis supported?

**Yes, strongly on *coverage*.** On this corpus, **48.3%** of frames had **zero** YOLO11 detections, while the supplemental open-vocab detector produced **at least one** box on **all 240** frames. **116** of **120** YOLO-empty frames had supplemental detections (**100%** of YOLO-empty frames recovered in the sense of “something proposed”).

Interpretation: the **proposal branch is often silent** under YOLO11; any fusion or reliability head that needs proposals will see **systematic starvation** on about half the benchmark. That aligns with weak proposal–context overlap that is **partly** explained by missing hypotheses, not only by mask quality or classifier calibration.

**Caveat:** Grounding DINO is **prompt-driven** and was configured with a broad maritime/scene phrase list, so “always ≥1 box” partly reflects **open-vocab sensitivity** and not necessarily **maritime object precision**. Per-proposal box–water IoU percentiles remain **similar at the high end** to YOLO (many small boxes barely overlap water). Use overlays in `outputs/overlays_curated/high_sup_low_water_iou/` for **suspicious** high-count / low-overlap behavior.

---

## B. Does the supplemental detector give materially better proposal coverage?

**Yes.** Summary metrics (full detail in `experiments/detector_coverage_diagnostic/outputs/report/comparison_tables.md`):

| Metric | YOLO11 | Grounding DINO (supp.) |
|--------|--------|-------------------------|
| Frames with ≥1 detection | 124 / 240 | 240 / 240 |
| Fraction zero-det frames | 0.483 | 0.000 |
| Avg proposals / frame | ~1.94 | ~18.6 |

Per-bag, the largest YOLO **emptiness** was **`dusk_party_glare`** (~92.5% zero-det) and **`move_pass_launch`** (~80%); supplemental still proposed on every frame.

---

## C. Does it give materially better overlap with the water/context branch?

**Mostly yes at the frame level, with nuance.**

- **Heuristic “any proposal touches water”:** YOLO **46.7%** of frames vs supplemental **99.2%** — largely because half the frames had **no** YOLO boxes at all.
- **Max box–water IoU per frame:** median **0** for YOLO vs **~0.033** for supplemental; **p95** **~0.029** (YOLO) vs **~0.958** (supplemental). The very high supplemental **p95** is driven by a subset of frames (e.g. **`move_pass_launch`**) where a large detection aligns heavily with the water mask (structure + scene layout); **not** automatically “better semantics.”

**Bottom line:** supplemental improves **opportunity** for proposal–mask interaction on YOLO-empty frames; it does **not** remove the need to **filter** proposals (score, size, NMS, water-prior gating) before treating them as reliable training signal.

---

## D. Next best action

1. **Keep calibrating the current reliability model alone?**  
   **Insufficient as the only lever** if ~half the frames lack YOLO proposals: the head cannot learn stable proposal–context structure on **missing inputs**.

2. **Switch or add a different detector?**  
   **Strong candidate next engineering step:** evaluate **faster/lighter** open-vocab or **maritime-tuned** closed-set detectors **inside the same JSON contract**, plus **YOLO26** on the existing adapter — **before** a large labeling campaign.

3. **Manual labeling?**  
   - **Not required** solely to confirm the bottleneck — this experiment already shows **severe YOLO sparsity** vs a reasonable open-vocab baseline.  
   - **Recommended:** a **small manually scored evaluation subset** (order **tens** of frames stratified by bag and YOLO-empty vs nonempty) to measure **precision** of supplemental boxes vs operational “useful object” criteria and to tune thresholds/prompts.  
   - **Large** labeling for a **custom maritime detector** is **not yet mandatory** as the immediate gate; treat it as a **Phase 5+** option if open-vocab + gating cannot meet latency/accuracy product requirements.

**Explicit manual-labeling bucket:** **(2)** — *a small manually labeled evaluation subset is the next sensible step* for **ground-truth quality metrics**, in parallel with detector swap experiments — **not (3)** yet as the primary path.

---

## Artifacts to review first

- `experiments/detector_coverage_diagnostic/outputs/report/yolo11_vs_grounding_dino_comparison.json`
- `experiments/detector_coverage_diagnostic/outputs/report/comparison_tables.md`
- `experiments/detector_coverage_diagnostic/outputs/overlays_curated/yolo_empty_sup_nonempty/`
- `experiments/detector_coverage_diagnostic/outputs/overlays_curated/high_sup_low_water_iou/`
