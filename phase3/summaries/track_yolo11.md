# YOLO11 (`yolo11n.pt`)

**Status: PARTIALLY WORKING**

- **Verified:** 240/240 frames, Ultralytics predict + `plot()` overlays, detection metadata present.
- **Full run:** ~36 ms mean / ~27.6 FPS, ~65 MiB peak CUDA.
- **Temporal:** mean ~2.1 detections/frame, p50 = 1, max 14 — reasonable for COCO on maritime imagery but **not** semantically aligned with USV tasks without retraining.
