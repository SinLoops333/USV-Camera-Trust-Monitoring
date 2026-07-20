# Mask2Former (ADE20K semantic)

**Status: PARTIALLY WORKING**

- **Checkpoint:** `facebook/mask2former-swin-tiny-ade-semantic`
- **Verified explicitly:** 240/240 frames, `post_process_semantic_segmentation` outputs, overlays saved; `metrics.json` includes full temporal class-count stats; peak CUDA **~1163 MiB**.
- **Full run:** ~165 ms mean / ~6.0 FPS.
- **Warnings:** Hugging Face processor deprecation notices (non-fatal).
- **Limitation:** Same ADE domain gap as SegFormer; highest VRAM of the five.
