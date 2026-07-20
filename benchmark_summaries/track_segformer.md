# SegFormer-B0 (ADE20K)

**Status: PARTIALLY WORKING**

- **Checkpoint:** `nvidia/segformer-b0-finetuned-ade-512-512` (public; avoids gated `facebook/segformer-*` ids).
- **Verified:** 240/240 frames; semantic maps non-constant; ~8 classes/frame typical.
- **Full run:** ~130 ms mean / ~7.7 FPS, **~795 MiB** peak CUDA.
- **Limitation:** ADE classes ≠ water/shore/buoy semantics; useful for cost/stability characterization only.
