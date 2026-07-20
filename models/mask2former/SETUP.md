# Track 5 — Mask2Former semantic (Hugging Face Transformers)

## Model ID

Default: `facebook/mask2former-swin-tiny-ade-semantic` (ADE20K semantic checkpoint).

## Install

```bash
pip3 install transformers timm accelerate opencv-python-headless pyyaml torch
```

## Run

```bash
python3 infer.py --config ../../configs/benchmark.yaml
```

## Note

Mask2Former is heavier than SegFormer-B0. Expect higher latency and VRAM use — that is a **feature** of this benchmark (cost vs quality trade space for later fusion design).
