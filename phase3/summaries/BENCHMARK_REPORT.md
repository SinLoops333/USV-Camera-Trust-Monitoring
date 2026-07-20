# Phase 3 benchmark report (repair + full 240-frame pass)

**Workspace:** `~/catkin_ws/src/4WD_description/src/camera/camera_phase3_restart`  
**Last updated:** 2026-04-15

## 1. Which tracks truly work?

- **legacy_waterseg** is the only track rated **WORKING** under our strict definition: it reuses the **real** Phase 2 checkpoint, loading rules, and inference/post-processing from `camera_ai_overlay_node.py`.

## 2. Which tracks only partially work?

- **YOLO11, YOLO26, SegFormer, Mask2Former** are **PARTIALLY WORKING**: the engineering path (load → infer → save overlays + metrics) is correct, but pretrained tasks are **COCO** or **ADE20K**, not USV/maritime semantics. YOLO26 is especially **sparse** on this frame set (median 0 detections).

## 3. Which tracks failed?

- **None** after the legacy segmenter fix.

## 4. What was fixed in this pass?

### Legacy segmenter (root cause)

PyTorch 2.x `torch.load(..., weights_only=True)` **cannot** unpickle a full `Linknet` module. The fallback `weights_only=False` **must** run only **after** installing the same **SMP + torchvision shims** as Phase 2, because the pickle references `segmentation_models_pytorch.linknet.*` (legacy module paths). The first-pass wrapper attempted `weights_only=True`, caught only `TypeError`, then loaded without always applying shims before unpickling — the load failed silently and `model` stayed `None`, so every frame returned `model_not_loaded` while the timing loop still “succeeded.”

**Fix:** align `_safe_torch_load` with Phase 2: catch **any** exception on the `weights_only` attempt, install shims, then `weights_only=False`. Port inference to match Phase 2: **sigmoid**, **Otsu** thresholding, **WATER_IS_INVERTED_MASK**, **auto_invert_extremes**, and the **same overlay styling** (tint + contours + optional shoreline).

### Benchmark harness

- `run_common.run_loop`: optional **CUDA peak memory**, **unbounded per-frame meta** (`per_frame_meta_cap: 0`), and **temporal_summary** blocks (e.g. water fraction / detection counts / class counts).
- `configs/benchmark.yaml`: `max_frames: 0` for the **full 240-frame** manifest; explicit legacy WaterSeg params matching the ROS node.

## 5. Full-frame rerun

All five tracks were re-run on the **existing** 240 PNGs + `manifest.jsonl` (no re-extraction). Each produced **240** successful frames, **0** failures, updated `metrics.json`, and refreshed overlays.

## 6. Most promising for next phase (non-binding)

- **Water / context prior:** **legacy_waterseg** — cheap, domain-aligned mask, low VRAM.
- **Proposal branch raw material:** **YOLO11** > **YOLO26** on this slice (higher detection rate and less “empty frame” behavior), but both need domain adaptation or different priors for USV.
- **Rich but off-domain semantics:** **SegFormer** vs **Mask2Former** — Mask2Former costs **~1.2 GB** peak vs **~0.8 GB** for SegFormer here; both are ADE-only without fine-tuning.

## 7. Limitations remaining

- No ground truth; metrics are **latency, memory, stability proxies, and qualitative overlays**.
- ADE/COCO labels **do not** match water/shore/buoy semantics.
- `metrics.json` embeds full `per_frame_meta` for 240 frames — large file; keep `outputs/` out of git (see `.gitignore`).

## 8. Is this benchmark phase “complete”?

For the scoped goals (**independent tracks, shared frames, honest logs, no fusion**): **yes**. You have five runnable tracks, one domain-aligned **WORKING** segmenter, four **PARTIALLY WORKING** off-the-shelf tracks with documented domain gaps, full-frame timings, and reproducible scripts.

Next phase items (fusion, calibration, labeling) are explicitly **out of scope** here.
