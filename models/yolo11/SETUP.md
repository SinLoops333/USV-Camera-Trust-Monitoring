# Track 2 — YOLO11 (Ultralytics)

## Source

- Package: [Ultralytics](https://github.com/ultralytics/ultralytics)
- Default weights: `yolo11n.pt` (auto-downloaded on first run if missing)

## Version note

YOLO11 ships with **ultralytics 8.3.x+**. This workspace was smoke-tested with **8.4.37** after `pip install -U ultralytics`.

## Install

```bash
pip3 install -U ultralytics opencv-python-headless pyyaml torch
```

## Run

```bash
python3 infer.py --config ../../configs/benchmark.yaml
```

Weights cache: Ultralytics downloads into the current working directory unless you set `YOLO_CONFIG_DIR` / pass absolute `model` path in `configs/benchmark.yaml`.

## Outputs

- `outputs/yolo11/metrics.json` — latency + detection count stats (subset of per-frame meta).
- `outputs/yolo11/overlays/*.png` — COCO pretrained boxes (domain mismatch expected on water scenes).
