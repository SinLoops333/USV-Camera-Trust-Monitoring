#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SHARED = os.path.normpath(os.path.join(_HERE, "..", "_shared"))
sys.path.insert(0, _SHARED)
from run_common import load_yaml, resolve_project_paths, run_loop  # noqa: E402


def main() -> int:
    from ultralytics import YOLO

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(_HERE, "..", "..", "configs", "benchmark.yaml"))
    args = ap.parse_args()
    cfg = load_yaml(os.path.abspath(args.config))
    root = resolve_project_paths(cfg)
    sub = cfg.get("yolo26", {})
    weights = str(sub.get("model", "models/yolo_weights/yolo26n.pt"))
    if not os.path.isabs(weights):
        weights = os.path.join(root, weights)
    imgsz = int(sub.get("imgsz", 640))
    conf = float(sub.get("conf", 0.25))

    device = 0 if cfg.get("device") == "cuda" else "cpu"
    try:
        model = YOLO(weights)
    except Exception as e:
        err = {
            "track": "yolo26",
            "status": "failed_init",
            "error": str(e),
            "hint": "Try: pip install -U ultralytics (8.4+ verified for yolo26n.pt)",
        }
        out = os.path.join(root, cfg.get("outputs_root", "outputs"), "yolo26", "metrics.json")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(err, f, indent=2)
        print(json.dumps(err, indent=2))
        return 1

    def on_frame(path: str, bag: str):
        bgr = cv2.imread(path)
        if bgr is None:
            return None, {"error": "imread_failed"}
        res = model.predict(source=bgr, imgsz=imgsz, conf=conf, device=device, verbose=False)
        r = res[0]
        vis = r.plot()
        n = 0
        confs: list = []
        if r.boxes is not None and r.boxes.conf is not None:
            n = int(len(r.boxes))
            confs = [float(x) for x in r.boxes.conf.cpu().numpy().tolist()]
        meta = {
            "bag": bag,
            "num_detections": n,
            "conf_mean": float(np.mean(confs)) if confs else 0.0,
            "conf_p50": float(np.percentile(confs, 50)) if confs else 0.0,
        }
        return vis, meta

    summ = run_loop(root, cfg, "yolo26", on_frame)
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
