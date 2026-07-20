#!/usr/bin/env python3
"""Standalone WaterSeg inference for Phase 3 — matches Phase 2 overlay node behavior."""

from __future__ import annotations

import argparse
import json
import os
import sys
import types
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
_SHARED = os.path.normpath(os.path.join(_HERE, "..", "_shared"))
if _SHARED not in sys.path:
    sys.path.insert(0, _SHARED)
from run_common import load_yaml, resolve_project_paths, run_loop  # noqa: E402

# Same as camera_ai_overlay_node.py
WATER_IS_INVERTED_MASK = True


def _imagenet_normalize_rgb_u8(img_rgb_u8: np.ndarray) -> np.ndarray:
    img = img_rgb_u8.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img = (img - mean) / std
    return np.transpose(img, (2, 0, 1))


def _make_pkg(fullname: str) -> types.ModuleType:
    m = types.ModuleType(fullname)
    m.__path__ = []
    return m


def _alias_module(old_name: str, new_name: str) -> bool:
    try:
        new_mod = __import__(new_name, fromlist=["*"])
    except Exception:
        return False
    parent = old_name.rsplit(".", 1)[0]
    if parent and parent not in sys.modules:
        sys.modules[parent] = _make_pkg(parent)
    elif parent and not hasattr(sys.modules[parent], "__path__"):
        setattr(sys.modules[parent], "__path__", [])
    sys.modules[old_name] = new_mod
    return True


def _install_torchvision_compat_shim() -> None:
    try:
        import torchvision.models.mobilenet as mobilenet_mod
    except Exception:
        return
    if not hasattr(mobilenet_mod, "ConvBNReLU"):

        class ConvBNReLU(nn.Sequential):
            def __init__(self, in_planes, out_planes, kernel_size=3, stride=1, groups=1, norm_layer=None):
                if norm_layer is None:
                    norm_layer = nn.BatchNorm2d
                padding = (kernel_size - 1) // 2
                super().__init__(
                    nn.Conv2d(
                        in_planes,
                        out_planes,
                        kernel_size=kernel_size,
                        stride=stride,
                        padding=padding,
                        groups=groups,
                        bias=False,
                    ),
                    norm_layer(out_planes),
                    nn.ReLU6(inplace=True),
                )

        mobilenet_mod.ConvBNReLU = ConvBNReLU  # type: ignore

    if not hasattr(mobilenet_mod, "InvertedResidual"):

        class InvertedResidual(nn.Module):
            def __init__(self, inp, oup, stride, expand_ratio, norm_layer=None):
                super().__init__()
                if norm_layer is None:
                    norm_layer = nn.BatchNorm2d
                assert stride in [1, 2]
                hidden_dim = int(round(inp * expand_ratio))
                self.use_res_connect = stride == 1 and inp == oup
                layers: list = []
                if expand_ratio != 1:
                    layers.append(mobilenet_mod.ConvBNReLU(inp, hidden_dim, kernel_size=1, norm_layer=norm_layer))
                layers.extend(
                    [
                        mobilenet_mod.ConvBNReLU(
                            hidden_dim, hidden_dim, stride=stride, groups=hidden_dim, norm_layer=norm_layer
                        ),
                        nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                        norm_layer(oup),
                    ]
                )
                self.conv = nn.Sequential(*layers)

            def forward(self, x):
                if self.use_res_connect:
                    return x + self.conv(x)
                return self.conv(x)

        mobilenet_mod.InvertedResidual = InvertedResidual  # type: ignore


def _install_smp_compat_shim() -> None:
    try:
        import segmentation_models_pytorch as smp  # noqa: F401
    except Exception:
        return
    pkg_name = "segmentation_models_pytorch.linknet"
    if pkg_name not in sys.modules:
        sys.modules[pkg_name] = _make_pkg(pkg_name)
    if "segmentation_models_pytorch.linknet.model" not in sys.modules:
        import segmentation_models_pytorch as smp

        mm = types.ModuleType("segmentation_models_pytorch.linknet.model")
        mm.Linknet = smp.Linknet
        sys.modules["segmentation_models_pytorch.linknet.model"] = mm
    ok = _alias_module(
        "segmentation_models_pytorch.linknet.decoder",
        "segmentation_models_pytorch.decoders.linknet.decoder",
    )
    if not ok and "segmentation_models_pytorch.linknet.decoder" not in sys.modules:
        sys.modules["segmentation_models_pytorch.linknet.decoder"] = types.ModuleType(
            "segmentation_models_pytorch.linknet.decoder"
        )


def _safe_torch_load(path: str, device: str):
    """Match camera_ai_overlay_node.WaterSegOverlayNode._safe_torch_load."""
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        pass
    except Exception:
        pass

    _install_torchvision_compat_shim()
    _install_smp_compat_shim()
    return torch.load(path, map_location=device, weights_only=False)


def _load_model(path: str, device: str) -> Tuple[Optional[torch.nn.Module], Optional[str]]:
    try:
        obj = _safe_torch_load(path, device)
    except Exception as e:
        return None, f"torch.load failed: {e!r}"
    if isinstance(obj, torch.nn.Module):
        obj.to(device)
        obj.eval()
        return obj, None
    return None, f"checkpoint is not torch.nn.Module (got {type(obj)!r})"


def _prob_to_mask_nonwater(prob01: np.ndarray, use_otsu: bool) -> Tuple[np.ndarray, float]:
    prob_u8 = np.clip(prob01 * 255.0, 0, 255).astype(np.uint8)
    if use_otsu:
        thr_u8, mask_u8 = cv2.threshold(prob_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return mask_u8, float(thr_u8) / 255.0
    thr = 0.5
    mask_u8 = (prob01 >= thr).astype(np.uint8) * 255
    return mask_u8, thr


def _make_overlay_phase2(
    bgr: np.ndarray,
    water_mask_u8: np.ndarray,
    overlay_alpha: float,
    draw_contours: bool,
    draw_shoreline: bool,
) -> np.ndarray:
    """Visual style aligned with camera_ai_overlay_node._make_overlay (water tint + contours)."""
    overlay = bgr.copy()
    water = water_mask_u8 > 0
    if np.any(water):
        tint = np.zeros_like(overlay, dtype=np.uint8)
        tint[:, :, 0] = 255
        a = float(np.clip(overlay_alpha, 0.0, 1.0))
        overlay[water] = (a * tint[water] + (1.0 - a) * overlay[water]).astype(np.uint8)
    if draw_contours:
        contours, _ = cv2.findContours(water_mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)
    if draw_shoreline:
        h, w = water_mask_u8.shape
        frac = (water_mask_u8 > 0).mean(axis=1)
        shore = -1
        for i in range(h - 2, 1, -1):
            if frac[i] < 0.5 <= frac[i + 1]:
                shore = i
                break
        if shore > 0:
            cv2.line(overlay, (0, shore), (w - 1, shore), (0, 0, 255), 3)
    return overlay


class Runner:
    def __init__(self, cfg: Dict[str, Any], device: str):
        sub = cfg.get("legacy_waterseg", {})
        self.path = str(
            sub.get(
                "model_path",
                "/home/sinloops/catkin_ws/src/4WD_description/src/camera/WaterSegNets/trained_models/"
                "model_Linknet_mobilenet_v2_DiceLoss_best_model40.pth",
            )
        )
        self.w = int(sub.get("input_w", 256))
        self.h = int(sub.get("input_h", 256))
        self.use_otsu = bool(sub.get("use_otsu", True))
        self.auto_invert_extremes = bool(sub.get("auto_invert_extremes", True))
        self.overlay_alpha = float(sub.get("overlay_alpha", 0.40))
        self.draw_contours = bool(sub.get("draw_contours", True))
        self.draw_shoreline = bool(sub.get("draw_shoreline", True))
        self.device = device
        self.model, self.load_error = _load_model(self.path, device)

    def infer_water_mask(self, bgr: np.ndarray) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """Return full-res water mask (uint8, 255=water) and meta; no overlay."""
        meta: Dict[str, Any] = {}
        if self.model is None:
            return None, {"error": "model_not_loaded", "load_error": self.load_error}

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
        chw = _imagenet_normalize_rgb_u8(resized)
        x = torch.from_numpy(chw).float().unsqueeze(0).to(self.device)

        try:
            with torch.no_grad():
                y = self.model.predict(x) if hasattr(self.model, "predict") else self.model(x)
                if isinstance(y, (list, tuple)):
                    y = y[0]
                y = torch.sigmoid(y.float())
            prob_small = np.squeeze(y.squeeze().detach().cpu().numpy())
            if prob_small.ndim != 2:
                raise RuntimeError(f"Unexpected output shape: {prob_small.shape}")

            nonwater_small, used_thr = _prob_to_mask_nonwater(prob_small, self.use_otsu)
            nonwater = cv2.resize(nonwater_small, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)

            if WATER_IS_INVERTED_MASK:
                water = 255 - nonwater
            else:
                water = nonwater.copy()

            if self.auto_invert_extremes:
                frac = float(np.mean(water > 0))
                if frac > 0.98 or frac < 0.02:
                    water = 255 - water

            meta["otsu_thr"] = used_thr
            meta["water_area_frac"] = float(np.mean(water > 0))
            meta["mask_mean_u8"] = float(np.mean(water))
            meta["image_height"] = int(bgr.shape[0])
            meta["image_width"] = int(bgr.shape[1])
            return water, meta
        except Exception as e:
            return None, {"error": "inference_failed", "detail": str(e)}

    def infer(self, bgr: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        water, meta = self.infer_water_mask(bgr)
        if water is None:
            return bgr, meta
        vis = _make_overlay_phase2(
            bgr, water, self.overlay_alpha, self.draw_contours, self.draw_shoreline
        )
        return vis, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(_HERE, "..", "..", "configs", "benchmark.yaml"))
    args = ap.parse_args()
    cfg_path = os.path.abspath(args.config)
    cfg = load_yaml(cfg_path)
    root = resolve_project_paths(cfg)
    dev = cfg.get("device", "cuda")
    if dev == "cuda" and not torch.cuda.is_available():
        dev = "cpu"
    runner = Runner(cfg, dev)

    if runner.model is None:
        err_path = os.path.join(root, cfg.get("outputs_root", "outputs"), "legacy_waterseg", "metrics.json")
        os.makedirs(os.path.dirname(err_path), exist_ok=True)
        payload = {
            "track": "legacy_waterseg",
            "status": "FAILED",
            "error": runner.load_error or "unknown_load_failure",
        }
        with open(err_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(json.dumps(payload, indent=2))
        return 1

    def on_frame(path: str, bag: str):
        bgr = cv2.imread(path)
        if bgr is None:
            return None, {"error": "imread_failed", "path": path}
        vis, meta = runner.infer(bgr)
        meta["bag"] = bag
        return vis, meta

    summ = run_loop(root, cfg, "legacy_waterseg", on_frame)
    print(json.dumps(summ, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
