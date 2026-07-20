# Track 4 — SegFormer (Hugging Face Transformers)

## Model ID

Default in `configs/benchmark.yaml`:

`nvidia/segformer-b0-finetuned-ade-512-512`

(Uses a **public** checkpoint; several `facebook/segformer-*` ids are gated or renamed.)

## Install

```bash
pip3 install transformers timm accelerate opencv-python-headless pyyaml torch
```

## Domain note

ADE20K classes are **not** maritime-specific. Expect “blobby” regions — useful for **latency / stability / output structure** benchmarking only.

## Run

```bash
python3 infer.py --config ../../configs/benchmark.yaml
```
