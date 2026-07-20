#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

_HERE = os.path.dirname(os.path.abspath(__file__))
_SHARED = os.path.normpath(os.path.join(_HERE, "..", "_shared"))
sys.path.insert(0, _SHARED)
from run_common import load_yaml, resolve_project_paths, run_loop  # noqa: E402


def _colorize(seg: np.ndarray) -> np.ndarray:
    out = np.zeros((seg.shape[0], seg.shape[1], 3), dtype=np.uint8)
    ids = np.unique(seg)
    for cid in ids:
        hue = int(180 * (int(cid) % 40) / 40)
        out[seg == cid] = (hue, 255, 220)
    return cv2.cvtColor(out, cv2.COLOR_HSV2BGR)


class Runner:
    def __init__(self, model_id: str, device: str):
        from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

        self.device = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
        self.processor = SegformerImageProcessor.from_pretrained(model_id)
        self.model = SegformerForSemanticSegmentation.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()

    def infer(self, bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        inputs = self.processor(images=pil, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self.model(**inputs)
        logits = out.logits
        up = torch.nn.functional.interpolate(
            logits,
            size=pil.size[::-1],
            mode="bilinear",
            align_corners=False,
        )
        pred = up.argmax(dim=1)[0].cpu().numpy().astype(np.int32)
        colored = _colorize(pred)
        overlay = cv2.addWeighted(bgr, 0.55, colored, 0.45, 0)
        u, cts = np.unique(pred, return_counts=True)
        frac = {int(i): float(ct) / pred.size for i, ct in zip(u, cts)}
        top = sorted(frac.items(), key=lambda x: -x[1])[:5]
        meta = {
            "num_classes_in_frame": int(len(u)),
            "top5_class_area_frac": top,
            "pred_min": int(pred.min()),
            "pred_max": int(pred.max()),
        }
        return overlay, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(_HERE, "..", "..", "configs", "benchmark.yaml"))
    args = ap.parse_args()
    cfg = load_yaml(os.path.abspath(args.config))
    root = resolve_project_paths(cfg)
    mid = str(cfg.get("segformer", {}).get("model_id", "nvidia/segformer-b0-finetuned-ade-512-512"))
    dev = cfg.get("device", "cuda")
    try:
        runner = Runner(mid, dev)
    except Exception as e:
        err = {"track": "segformer", "status": "failed_init", "error": str(e)}
        outp = os.path.join(root, cfg.get("outputs_root", "outputs"), "segformer", "metrics.json")
        os.makedirs(os.path.dirname(outp), exist_ok=True)
        with open(outp, "w", encoding="utf-8") as f:
            json.dump(err, f, indent=2)
        print(json.dumps(err, indent=2))
        return 1

    def on_frame(path: str, bag: str):
        bgr = cv2.imread(path)
        if bgr is None:
            return None, {"error": "imread_failed"}
        vis, meta = runner.infer(bgr)
        meta["bag"] = bag
        return vis, meta

    summ = run_loop(root, cfg, "segformer", on_frame)
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
