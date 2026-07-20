# Legacy WaterSeg (Phase 2 LinkNet + MobileNetV2)

**Status: WORKING**

- **Checkpoint:** `../camera/WaterSegNets/trained_models/model_Linknet_mobilenet_v2_DiceLoss_best_model40.pth` (read-only from legacy tree).
- **Source of truth:** `camera_ai_overlay_node.py` — same `torch.load` strategy, torchvision MobileNet shims, SMP `linknet` path aliases, sigmoid + Otsu + mask inversion + auto-invert extremes, overlay tint/contours/shoreline.
- **Load fix:** Shims must exist **before** `weights_only=False` unpickling; `weights_only=True` alone cannot restore this checkpoint on PyTorch 2.x.
- **Full run (240 frames):** ~93 ms mean latency, ~10.8 FPS, ~37 MiB peak CUDA; `water_area_frac` temporal std ≈ 0.095 (non-degenerate).
