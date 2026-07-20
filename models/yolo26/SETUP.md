# Track 3 — YOLO26 (Ultralytics)

## Source

- [Ultralytics YOLO26 docs](https://docs.ultralytics.com/models/yolo26/)
- Default weights: `yolo26n.pt` (requires **newer** Ultralytics than some Noetic-era pin)

## Install

```bash
pip3 install -U ultralytics
```

If `yolo26n.pt` fails to resolve, check `pip show ultralytics` — **8.4.x** downloaded `yolo26n.pt` successfully in this environment.

## Run

```bash
python3 infer.py --config ../../configs/benchmark.yaml
```

## Failure modes (document honestly)

- Older `ultralytics==8.3.x` may **not** know `yolo26n.pt` → upgrade or pin a known-good 8.4+ release.
- CPU-only machines: lower `imgsz` in YAML for sanity.
