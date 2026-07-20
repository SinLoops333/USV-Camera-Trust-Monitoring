# Repair pass report (2026-04-15)

## Objectives

1. Make **legacy_waterseg** load the real Phase 2 model (not a timing-only stub).
2. Re-verify YOLO11, YOLO26, SegFormer, Mask2Former against real outputs.
3. Re-run **all** tracks on the **full 240-frame** manifest.
4. Refresh summaries with strict **WORKING / PARTIALLY WORKING / FAILED** labels.

## Code changes

| Area | Change |
|------|--------|
| `models/legacy_waterseg/infer.py` | `_safe_torch_load` matches Phase 2: catch any `weights_only=True` failure; install torchvision + SMP shims; `weights_only=False`. Inference ported: `predict`/`forward`, sigmoid, Otsu, inversion, auto-invert extremes, Phase 2 overlay (tint, contours, shoreline). Early exit with explicit JSON if load still fails. |
| `models/_shared/run_common.py` | CUDA peak memory; `per_frame_meta_cap: 0` = unlimited; `temporal_summary` from all per-frame meta. |
| `configs/benchmark.yaml` | `max_frames: 0`, `per_frame_meta_cap: 0`, `log_cuda_peak_mib: true`, legacy WaterSeg params aligned with ROS defaults. |
| `scripts/verify_outputs.py` | Optional quick overlay brightness/variance + metrics preview. |

## Root cause (legacy)

`torch.load(weights_only=True)` cannot unpickle `Linknet`. The unpickle path needs `segmentation_models_pytorch.linknet` module aliases **registered before** `weights_only=False`. The previous wrapper often failed load and returned `model_not_loaded` for every frame.

## Verification

- Legacy: per-frame meta includes `otsu_thr`, `water_area_frac`; **no** `model_not_loaded`.
- Others: 240 successes, 0 failures; Mask2Former inspected via `metrics.json`, overlays, and `verify_outputs.py`.

## Benchmark phase completeness

For **Phase 3 scope** (isolated tracks, shared frames, no fusion): **complete** after this pass.
