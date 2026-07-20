# Decision: Mask2Former as the active default context branch

## Summary

After a **controlled context ablation** with **Grounding DINO fixed** as the proposal branch, **Mask2Former** (Swin-T, ADE semantic → binary water mask via `HFADESemanticWaterAdapter`) produced the strongest Phase 5 reliability behavior: higher **PR-AUC**, non-trivial **precision/recall/F1** at 0.5, and **meaningful MC-dropout variance**, versus **legacy_waterseg** (weakest) and **SegFormer** (intermediate PR-AUC but still all-negative at 0.5).

**Decision:** The **active default** paired stack is **DINO + Mask2Former** (`configs/paired_stack.yaml`). **legacy_waterseg** and **SegFormer** remain **preserved baselines** for ablation and regression checks. The **proposal branch** stays **Grounding DINO**; **YOLO11** remains the **proposal** baseline (`configs/paired_stack_yolo11_baseline.yaml`).

## Active vs baseline configs

| Role | Config |
|------|--------|
| **Active** (DINO + Mask2Former) | `configs/paired_stack.yaml` |
| DINO + legacy_waterseg | `configs/paired_stack_dino_legacy_waterseg_baseline.yaml`, `configs/context_ablation/paired_stack_waterseg.yaml` |
| DINO + SegFormer | `configs/context_ablation/paired_stack_segformer.yaml` |
| DINO + Mask2Former (same paths as active) | `configs/context_ablation/paired_stack_mask2former.yaml` |
| YOLO11 + legacy_waterseg | `configs/paired_stack_yolo11_baseline.yaml` |

Artifacts for legacy_waterseg, SegFormer, and YOLO baselines were **not** removed; context outputs remain under `data/branch_outputs/context/`.

## Next bottleneck (not proposal work)

Proxy labels still use **v2 rules** tuned under **YOLO + legacy_waterseg** geometry. Mask2Former changes **box–water IoU** and **water_frac** distributions, so **label-spec recalibration** on **DINO + Mask2Former** is the intended next step—not another proposal or context comparison.

## Recalibration preparation (next step only)

Under **unchanged v2** rules, DINO + **Mask2Former** (see `data/labels/reliability_proxy_v2_dino_mask2former_report.json`) shifts mass vs DINO + **legacy_waterseg** (`data/labels/reliability_proxy_v2_grounding_dino_report.json` on `data/paired/`):

- **R2** (`hard_unreliable_iou_lt`, `hard_unreliable_water_frac_lt`) **increases** (≈2431 → ≈2596 on 4456 rows): joint IoU + in-box water floor is **sensitive** to Mask2Former’s different water boundaries; likely **first** threshold band to revisit.
- **Positive rate** drops (≈9.4% → ≈7.3%) with fewer **R7** (≈52 → ≈18): **R7**’s `nominal_moderate_*` band was tuned for legacy geometry; **recalibrate or re-weight** so nominal “moderate reliable” is not starved.
- **R5 / R3** counts shift slightly; **R6** remains large — ambiguous thresholds (`ambiguous_lean_reliable_*`, `reliable_*`) should be revisited **after** R2/R7 are grounded in Mask2Former empirical quantiles.

No full recalibration is applied in the promotion commit; Phase 5 training defaults now consume the Mask2Former manifest + labels so the **next PR** can focus on `configs/label_spec_reliability_v2.yaml` (or v2.1) against DINO + Mask2Former reports only.
