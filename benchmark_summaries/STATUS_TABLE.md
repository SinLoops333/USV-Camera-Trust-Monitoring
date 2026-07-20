# Track status (strict triage)

Rules used:

- **WORKING:** Model loads, inference matches the trusted Phase 2 path (where applicable), outputs are real, overlays are meaningful for the domain, no systematic meta errors.
- **PARTIALLY WORKING:** Pipeline is correct (load + infer + save) but the **pretrained task/labels are off-domain** (COCO / ADE20K vs maritime), so semantic usefulness is limited even when tensors look fine.
- **FAILED:** Does not load, does not infer, or wrapper runs without a real model.

| Track | Status | Rationale |
|-------|--------|-----------|
| legacy_waterseg | **WORKING** | LinkNet checkpoint loads after SMP/torchvision shims **before** `torch.load(..., weights_only=False)`; inference matches `camera_ai_overlay_node.py` (sigmoid, Otsu, inversion, auto-invert extremes, Phase 2 overlay style). Per-frame meta includes `otsu_thr`, `water_area_frac`; no `model_not_loaded`. |
| yolo11 | **PARTIALLY WORKING** | Ultralytics loads; 240/240 frames; overlays non-degenerate. COCO detector — sparse/irrelevant boxes on many water frames (mean ~2.1 dets, p50 = 1). |
| yolo26 | **PARTIALLY WORKING** | Same as YOLO11; even sparser on this bag slice (mean ~1.07, **p50 = 0**). Technically sound, weak proposal density without fine-tuning. |
| segformer | **PARTIALLY WORKING** | ADE20K semantics; stable class diversity (~8 classes/frame); **~795 MiB** peak CUDA — fine for bench, heavy vs WaterSeg. |
| mask2former | **PARTIALLY WORKING** | ADE semantic head verified on all 240 frames; **~1163 MiB** peak CUDA; transformer processor deprecation warnings only. |

**None FAILED** after this repair pass.
