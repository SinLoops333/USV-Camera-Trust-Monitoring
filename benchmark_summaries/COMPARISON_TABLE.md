# Cross-track comparison — **full manifest (240 frames)**

Run date: 2026-04-15 (repair pass).  
Config: `configs/benchmark.yaml` with `max_frames: 0`, shared `data/frames/manifest.jsonl`.

| Track | Status | Frames | Mean latency (ms) | p50 (ms) | Approx FPS | Peak CUDA (MiB) | Notes |
|-------|--------|--------|-------------------|----------|------------|-----------------|-------|
| legacy_waterseg | WORKING | 240 | 93.05 | (see metrics) | 10.75 | 37.4 | Phase 2–aligned mask + contours/shoreline overlay |
| yolo11 | PARTIAL | 240 | 36.25 | — | 27.59 | 64.6 | COCO `yolo11n.pt` |
| yolo26 | PARTIAL | 240 | 36.34 | — | 27.52 | 63.6 | COCO `yolo26n.pt` |
| segformer | PARTIAL | 240 | 130.47 | — | 7.66 | 794.9 | `nvidia/segformer-b0-finetuned-ade-512-512` |
| mask2former | PARTIAL | 240 | 165.43 | — | 6.04 | 1163.3 | `facebook/mask2former-swin-tiny-ade-semantic` |

### Temporal summaries (from `metrics.json`)

- **legacy_waterseg:** `water_area_frac` mean ≈ 0.54, std ≈ 0.095, min ≈ 0.066, max ≈ 0.62 — plausible variation across bags/lighting.
- **yolo11:** detections mean ≈ 2.08, std ≈ 3.45, max 14, min 0.
- **yolo26:** detections mean ≈ 1.07, std ≈ 1.92, max 8, min 0; **median frame has 0 boxes**.
- **segformer / mask2former:** ~8 distinct predicted class IDs per frame (ADE — not maritime labels).

### Qualitative overlay sanity

`scripts/verify_outputs.py` on 12 random overlays per track: non-zero variance in pixel statistics (not blank/solid-color degenerate outputs).

Artifacts: `outputs/<track>/overlays/*.png`, `outputs/<track>/metrics.json`.
