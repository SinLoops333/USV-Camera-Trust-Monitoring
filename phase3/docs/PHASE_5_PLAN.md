# Phase 5 — Course-corrected spec (primary: reliability classification)

**Workspace:** `camera_phase3_restart`  
**Status:** Controlling document after 2026-04-15 refinement. **Scaffold (Phase 4) stays frozen.**

---

## Audit summary (what changed)

| Topic | Prior drift | Corrected direction |
|-------|-------------|---------------------|
| Primary task | Heteroscedastic **IoU regression** as main Phase 5 | **Proposal–context reliability classification** \(p(r{=}1 \mid \text{pair})\) |
| Uncertainty | Aleatoric Gaussian on IoU as main | **MC dropout** on the reliability head (predictive mean / variance over forward passes) |
| Supervision | Target computed implicitly from geometry in training code | **Explicit label-generation pipeline** (versioned YAML + script + artifacts + report) |
| Data scope | Only the six-bag benchmark implied | **Documented broader bag inventory** (`docs/BAG_INVENTORY.md`); Phase 5 **default** remains verified `newbags_2021` until expansion is vetted |
| IoU path | Framed as the definition of Phase 5 | Retained as **auxiliary baseline / pretext** (`training/train_iou_baseline.py`, `configs/phase5_iou_baseline.yaml`) |

**Nothing was deleted:** IoU regression code, checkpoints, and harness remain usable.

---

## 1. Primary Phase 5 objective (locked)

**Task:** Binary **reliability** for each `ProposalContextPair`:

- **Input:** Handcrafted **paired** feature vector (same construction as `paired.fusion.fusion_head.pair_to_feature_vector`) — proposal branch + aligned context + frame-level context summaries. Modular: later swap to learned embeddings without changing manifests.
- **Output:** \(p(r=1 \mid \cdot)\) with \(r=1\) = “reliable / trustworthy / usable” and \(r=0\) = “degraded / inconsistent / low-trust” under **proxy** supervision (not human truth).
- **Loss:** **Weighted binary cross-entropy** (sample weights from the label generator for ambiguous proxy bands).
- **Uncertainty:** **MC dropout** — dropout active in the trunk; at validation, **repeated stochastic forwards** yield predictive mean and variance of the **probability** (epistemic-style spread).

**Modularity:** `paired_stack.yaml` supplies manifest paths and records `proposal_branch_impl` / `context_branch_impl` in run summaries. Training does not hardcode YOLO11 vs YOLO26 or WaterSeg vs SegFormer.

---

## 2. Auxiliary / baseline task (retained)

**Heteroscedastic IoU regression** on a **7-D global-only** input (no local mask overlap in \(x\)):

- **Code:** `training/train_iou_baseline.py`, `training/dataset.PairedFusionDataset`, `training/model.HeteroscedasticFusionMLP`
- **Config:** `configs/phase5_iou_baseline.yaml`
- **Purpose:** Pretext / geometric baseline / comparison — **not** the primary Phase 5 success criterion.

---

## 3. Supervision — explicit label generation (required)

**Rule spec (versioned):** `configs/label_spec_reliability_v1.yaml`  
**Generator (only supported entry):** `training/labels/generate_reliability_labels.py`  
**Artifacts:**

| Artifact | Role |
|----------|------|
| `data/labels/reliability_proxy_v1.jsonl` | One row per proposal: `y_reliable`, `sample_weight`, `provenance` (rules + signals) |
| `data/labels/reliability_proxy_v1_report.json` | Counts, rule histogram, SHA-256 of spec file |

**Principles:**

- Labels are **proxy**, documented, and **easy to revise** (bump `reliability_label_spec_version` when rules change).
- **No** silent pseudo-labeling inside the dataset or model.
- Strategy blends **bag tier** (nominal vs degraded collections), **detector score**, and **box–water consistency** (IoU, water fraction in box). This is **not** the legacy temporal trust stack.

Regenerate after changing the spec or manifest:

```bash
cd ~/catkin_ws/src/4WD_description/src/camera/camera_phase3_restart
PYTHONPATH=. python3 training/labels/generate_reliability_labels.py --config configs/phase5_reliability_train.yaml
```

---

## 4. Model / data path (primary)

```
proposal_paired_manifest.jsonl
        │
        ├─ generate_reliability_labels.py  →  data/labels/*.jsonl (+ report)
        │
        ├─ train/val split by bag_id
        │
        ├─ PairedReliabilityDataset: aligned JSON → handcrafted fusion vector
        │
        └─ ReliabilityFusionMLP → logits → weighted BCE
                │
                └─ MC dropout eval: mean/var of sigmoid(logits)
```

---

## 5. Broader data inventory (Phase 5 scope)

See **`docs/BAG_INVENTORY.md`** for:

- **94** bags under `~/bags/` (including **60** in `new_bags/out_uniform_batch`, **10** under `usv/` including the **6** benchmark files, plus indoor/other trees).
- Recommendations: **Phase 5 default** = verified `~/bags/usv/newbags_2021` only; additional USV files and `new_bags/*` = **later** after topic/camera verification (training expansion or generalization).

---

## 6. Training / evaluation harness

| Component | Path |
|-----------|------|
| Dispatcher | `training/train.py` (`--task reliability` default, `iou_baseline` for auxiliary) |
| Primary trainer | `training/train_reliability.py` |
| IoU baseline trainer | `training/train_iou_baseline.py` |
| Primary config | `configs/phase5_reliability_train.yaml` (alias: `configs/phase5_train.yaml`) |
| IoU config | `configs/phase5_iou_baseline.yaml` |

**Outputs (primary):** `outputs/phase5_reliability/<run_id>/` — `checkpoint_best.pt` (min val BCE), `checkpoint_best_pr_auc.pt`, `metrics.jsonl`, `mc_dropout_val.jsonl`, `summary.json`. **Operational default** (packaged checkpoint + calibrated threshold, not fixed 0.5): see `docs/ACTIVE_RELIABILITY_OPERATING_POINT.md` and `configs/active_reliability_operating_point.json`.

**MC dropout evaluation:** `train_reliability.py` keeps **dropout enabled** during `mc_dropout_probs` (multiple forwards) and logs aggregate statistics (`mc_pred_var_mean`, `mc_pred_var_p90`, etc.). Per-sample uncertainty dumps are deferred; extend `training/mc_dropout.py` if you need full val-set prediction files.

---

## 7. Deferred (not Phase 5)

- Human ratings or third-party “truth” detectors as primary labels.
- Full paper proposal (box/class) mean–variance heads and fusion **sampling**.
- Training on unverified bag collections listed in `BAG_INVENTORY.md`.
- Replacing handcrafted vectors with learned towers (interface-compatible follow-on).

---

## Success check (corrected Phase 5)

1. **Primary:** Reliability classification with **external** proxy label artifacts.  
2. **Auxiliary:** IoU regression path **preserved** and documented.  
3. **Uncertainty:** **MC dropout** mean/variance on validation (and hooks for inference).  
4. **Data:** Broader bag locations **documented**; default training scope explicit.  
5. **Modularity:** Stack remains **config-driven** for branch swaps.
