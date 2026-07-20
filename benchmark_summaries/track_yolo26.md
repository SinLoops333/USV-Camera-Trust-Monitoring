# YOLO26 (`yolo26n.pt`)

**Status: PARTIALLY WORKING**

- **Verified:** 240/240 frames; same harness as YOLO11.
- **Full run:** ~36 ms mean / ~27.5 FPS, ~64 MiB peak CUDA.
- **Temporal:** mean ~1.07 detections/frame, **p50 = 0**, max 8 — often empty; weaker “proposal density” than YOLO11 on this frame set despite similar latency.
