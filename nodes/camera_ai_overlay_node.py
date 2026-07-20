#!/usr/bin/env python3
"""
camera_ai_overlay_node.py

WaterSegNets water segmentation overlay + YOLOv8 detection overlay (local .pt files).

Input:
  ~input_topic (sensor_msgs/CompressedImage)
    default: /center_camera/image_color/compressed

Outputs:
  ~output_topic (sensor_msgs/Image)
    default: /center_camera/image_color_ai

  ~mask_topic (sensor_msgs/Image mono8)
    default: /center_camera/water_mask
"""

import time
import sys
import types
import os
from typing import Optional, Tuple, List

import numpy as np
import cv2
import rospy
import torch
import torch.nn as nn

from sensor_msgs.msg import Image, CompressedImage
from cv_bridge import CvBridge


# ---------------- DEFAULTS ----------------
_HERE = os.path.dirname(os.path.abspath(__file__))
_CAMERA_ROOT = os.path.normpath(os.path.join(_HERE, os.pardir))
DEFAULT_MODEL_PATH = os.path.join(
    _CAMERA_ROOT, "WaterSegNets", "trained_models",
    "model_Linknet_mobilenet_v2_DiceLoss_best_model40.pth",
)

DEFAULT_INPUT_TOPIC = "/center_camera/image_color/compressed"
DEFAULT_OUTPUT_TOPIC = "/center_camera/image_color_ai"
DEFAULT_MASK_TOPIC = "/center_camera/water_mask"

# Your model's positive class appears to be NON-WATER.
# We invert it so that "water mask" actually means water.
WATER_IS_INVERTED_MASK = True
# -----------------------------------------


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
    else:
        if parent and not hasattr(sys.modules[parent], "__path__"):
            setattr(sys.modules[parent], "__path__", [])

    sys.modules[old_name] = new_mod
    return True


def _install_torchvision_compat_shim():
    try:
        import torchvision.models.mobilenet as mobilenet_mod
    except Exception as e:
        rospy.logwarn("Could not import torchvision.models.mobilenet for shim: %s", str(e))
        return

    if not hasattr(mobilenet_mod, "ConvBNReLU"):

        class ConvBNReLU(nn.Sequential):
            def __init__(
                self,
                in_planes: int,
                out_planes: int,
                kernel_size: int = 3,
                stride: int = 1,
                groups: int = 1,
                norm_layer=None,
            ):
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

        mobilenet_mod.ConvBNReLU = ConvBNReLU
        rospy.loginfo("Installed torchvision shim: ConvBNReLU")

    if not hasattr(mobilenet_mod, "InvertedResidual"):

        class InvertedResidual(nn.Module):
            def __init__(self, inp, oup, stride, expand_ratio, norm_layer=None):
                super().__init__()
                if norm_layer is None:
                    norm_layer = nn.BatchNorm2d
                assert stride in [1, 2]
                hidden_dim = int(round(inp * expand_ratio))
                self.use_res_connect = (stride == 1 and inp == oup)

                layers = []
                if expand_ratio != 1:
                    layers.append(mobilenet_mod.ConvBNReLU(inp, hidden_dim, kernel_size=1, norm_layer=norm_layer))

                layers.extend([
                    mobilenet_mod.ConvBNReLU(hidden_dim, hidden_dim, stride=stride, groups=hidden_dim, norm_layer=norm_layer),
                    nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                    norm_layer(oup),
                ])
                self.conv = nn.Sequential(*layers)

            def forward(self, x):
                if self.use_res_connect:
                    return x + self.conv(x)
                return self.conv(x)

        mobilenet_mod.InvertedResidual = InvertedResidual
        rospy.loginfo("Installed torchvision shim: InvertedResidual")


def _install_smp_compat_shim():
    try:
        import segmentation_models_pytorch as smp  # noqa: F401
    except Exception as e:
        rospy.logerr("Cannot import segmentation_models_pytorch. Install it. Error: %s", str(e))
        return

    pkg_name = "segmentation_models_pytorch.linknet"
    if pkg_name not in sys.modules:
        sys.modules[pkg_name] = _make_pkg(pkg_name)
    else:
        if not hasattr(sys.modules[pkg_name], "__path__"):
            setattr(sys.modules[pkg_name], "__path__", [])

    if "segmentation_models_pytorch.linknet.model" not in sys.modules:
        try:
            import segmentation_models_pytorch as smp
            mm = types.ModuleType("segmentation_models_pytorch.linknet.model")
            mm.Linknet = smp.Linknet
            sys.modules["segmentation_models_pytorch.linknet.model"] = mm
        except Exception:
            pass

    ok = _alias_module(
        "segmentation_models_pytorch.linknet.decoder",
        "segmentation_models_pytorch.decoders.linknet.decoder",
    )
    if ok:
        rospy.loginfo("Aliased SMP old path: segmentation_models_pytorch.linknet.decoder")
    else:
        if "segmentation_models_pytorch.linknet.decoder" not in sys.modules:
            sys.modules["segmentation_models_pytorch.linknet.decoder"] = types.ModuleType(
                "segmentation_models_pytorch.linknet.decoder"
            )


class WaterSegOverlayNode:
    def __init__(self):
        # Topics (now param-driven)
        self.input_topic = str(rospy.get_param("~input_topic", DEFAULT_INPUT_TOPIC)).strip()
        self.output_topic = str(rospy.get_param("~output_topic", DEFAULT_OUTPUT_TOPIC)).strip()
        self.mask_topic = str(rospy.get_param("~mask_topic", DEFAULT_MASK_TOPIC)).strip()
        self.model_path = str(rospy.get_param("~model_path", DEFAULT_MODEL_PATH)).strip()

        # WaterSeg params
        self.force_cpu = bool(rospy.get_param("~force_cpu", False))
        self.model_input_w = int(rospy.get_param("~model_input_w", 256))
        self.model_input_h = int(rospy.get_param("~model_input_h", 256))

        self.use_otsu = bool(rospy.get_param("~use_otsu", True))
        self.auto_invert_extremes = bool(rospy.get_param("~auto_invert_extremes", True))

        self.overlay_alpha = float(rospy.get_param("~overlay_alpha", 0.40))
        self.draw_contours = bool(rospy.get_param("~draw_contours", True))
        self.draw_shoreline = bool(rospy.get_param("~draw_shoreline", True))
        self.put_debug_text = bool(rospy.get_param("~put_debug_text", True))

        self.log_every_n = int(rospy.get_param("~log_every_n", 30))
        self.frame_count = 0

        base_device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = "cpu" if self.force_cpu else base_device

        # YOLO params
        self.enable_yolo = bool(rospy.get_param("~enable_yolo", True))
        self.yolo_model = str(rospy.get_param("~yolo_model", "yolov8n")).strip().lower()
        self.yolo_weights_dir = str(rospy.get_param(
            "~yolo_weights_dir",
            os.path.join(_HERE, "yolo"),
        )).strip()
        self.yolo_force_cpu = bool(rospy.get_param("~yolo_force_cpu", False))
        self.yolo_imgsz = int(rospy.get_param("~yolo_imgsz", 640))
        self.yolo_conf = float(rospy.get_param("~yolo_conf", 0.25))
        self.yolo_iou = float(rospy.get_param("~yolo_iou", 0.45))
        self.yolo_max_det = int(rospy.get_param("~yolo_max_det", 50))
        self.yolo_half = bool(rospy.get_param("~yolo_half", True))
        self.yolo_only_boat_person = bool(rospy.get_param("~yolo_only_boat_person", False))

        self.bridge = CvBridge()

        rospy.loginfo("=== WaterSegOverlayNode (WaterSeg + YOLOv8) ===")
        rospy.loginfo("Input topic:        %s", self.input_topic)
        rospy.loginfo("Output topic:       %s", self.output_topic)
        rospy.loginfo("Mask topic:         %s", self.mask_topic)
        rospy.loginfo("WaterSeg model:     %s", self.model_path)
        rospy.loginfo("WaterSeg input (w,h): %d, %d", self.model_input_w, self.model_input_h)
        rospy.loginfo("WaterSeg device:    %s", self.device)
        rospy.loginfo("WATER_IS_INVERTED_MASK: %s", WATER_IS_INVERTED_MASK)

        self.model = self._load_model()

        self.yolo = None
        self.yolo_device = "cpu"
        if self.enable_yolo:
            self.yolo = self._load_yolo_local()
        else:
            rospy.loginfo("YOLO disabled (~enable_yolo:=false)")

        self.sub = rospy.Subscriber(self.input_topic, CompressedImage, self.cb_compressed,
                                    queue_size=1, buff_size=2**24)
        self.pub_overlay = rospy.Publisher(self.output_topic, Image, queue_size=1)
        self.pub_mask = rospy.Publisher(self.mask_topic, Image, queue_size=1)

        if self.model is None:
            rospy.logwarn("WaterSeg model not loaded. Water overlay will be passthrough.")
        if self.enable_yolo and self.yolo is None:
            rospy.logwarn("YOLO requested but not loaded. No boxes will be drawn.")

    def _safe_torch_load(self, path: str):
        try:
            return torch.load(path, map_location=self.device, weights_only=True)
        except TypeError:
            pass
        except Exception as e:
            rospy.logwarn("weights_only load failed, retrying pickle load. Error: %s", str(e))

        _install_torchvision_compat_shim()
        _install_smp_compat_shim()
        return torch.load(path, map_location=self.device)

    def _load_model(self) -> Optional[torch.nn.Module]:
        try:
            obj = self._safe_torch_load(self.model_path)
        except Exception as e:
            rospy.logerr("torch.load failed: %s", str(e))
            return None

        if isinstance(obj, torch.nn.Module):
            obj.to(self.device)
            obj.eval()
            rospy.loginfo("Loaded WaterSeg torch.nn.Module.")
            return obj

        rospy.logerr("WaterSeg checkpoint did not load into a torch.nn.Module. Type: %s", type(obj))
        return None

    def _decode_compressed(self, msg: CompressedImage) -> Optional[np.ndarray]:
        try:
            arr = np.frombuffer(msg.data, np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception as e:
            rospy.logerr("Decode compressed failed: %s", str(e))
            return None

    def _prob_to_mask_nonwater(self, prob01: np.ndarray):
        prob_u8 = np.clip(prob01 * 255.0, 0, 255).astype(np.uint8)

        if self.use_otsu:
            thr_u8, mask_u8 = cv2.threshold(prob_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            return mask_u8, float(thr_u8) / 255.0

        thr = 0.5
        mask_u8 = (prob01 >= thr).astype(np.uint8) * 255
        return mask_u8, thr

    def _infer_masks(self, bgr: np.ndarray):
        if self.model is None:
            return None, None, 0.0, 0.0

        t0 = time.time()

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.model_input_w, self.model_input_h), interpolation=cv2.INTER_LINEAR)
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

            nonwater_small, used_thr = self._prob_to_mask_nonwater(prob_small)
            nonwater = cv2.resize(nonwater_small, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)

            if WATER_IS_INVERTED_MASK:
                water = 255 - nonwater
            else:
                water = nonwater.copy()

            if self.auto_invert_extremes:
                frac = float(np.mean(water > 0))
                if frac > 0.98 or frac < 0.02:
                    water = 255 - water
                    nonwater = 255 - nonwater

            dt = time.time() - t0
            return nonwater, water, dt, used_thr

        except Exception as e:
            rospy.logerr("WaterSeg inference failed: %s", str(e))
            return None, None, 0.0, 0.0

    def _make_overlay(self, bgr: np.ndarray, water_mask_u8: np.ndarray, seg_dt: float, used_thr: float) -> np.ndarray:
        overlay = bgr.copy()

        water = (water_mask_u8 > 0)
        if np.any(water):
            tint = np.zeros_like(overlay, dtype=np.uint8)
            tint[:, :, 0] = 255
            a = float(np.clip(self.overlay_alpha, 0.0, 1.0))
            overlay[water] = (a * tint[water] + (1.0 - a) * overlay[water]).astype(np.uint8)

        if self.draw_contours:
            contours, _ = cv2.findContours(water_mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)

        if self.draw_shoreline:
            h, w = water_mask_u8.shape
            frac = (water_mask_u8 > 0).mean(axis=1)
            shore = -1
            for i in range(h - 2, 1, -1):
                if frac[i] < 0.5 <= frac[i + 1]:
                    shore = i
                    break
            if shore > 0:
                cv2.line(overlay, (0, shore), (w - 1, shore), (0, 0, 255), 3)

        if self.put_debug_text:
            pct = 100.0 * float(np.mean(water_mask_u8 > 0))
            txt1 = f"water={pct:.1f}% thr={used_thr:.2f}"
            txt2 = f"seg={seg_dt*1000.0:.1f}ms dev={self.device}"
            cv2.rectangle(overlay, (0, 0), (overlay.shape[1] - 1, 60), (0, 0, 0), -1)
            cv2.putText(overlay, txt1, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(overlay, txt2, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2, cv2.LINE_AA)

        return overlay

    def _resolve_yolo_weights_path(self) -> Optional[str]:
        name = self.yolo_model
        candidate = name if name.endswith(".pt") else f"{name}.pt"

        if os.path.isabs(candidate) and os.path.exists(candidate):
            return candidate

        p = os.path.join(self.yolo_weights_dir, candidate)
        if os.path.exists(p):
            return p

        for alt in ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"]:
            pa = os.path.join(self.yolo_weights_dir, alt)
            if os.path.exists(pa):
                rospy.logwarn("Requested YOLO '%s' not found. Falling back to %s", candidate, pa)
                return pa
        return None

    def _load_yolo_local(self):
        try:
            from ultralytics import YOLO
        except Exception as e:
            rospy.logerr("Failed to import ultralytics. Install with: pip3 install ultralytics. Error: %s", str(e))
            return None

        weights_path = self._resolve_yolo_weights_path()
        if weights_path is None:
            rospy.logerr("Could not find YOLO weights. Checked dir: %s", self.yolo_weights_dir)
            return None

        base = "cuda" if torch.cuda.is_available() else "cpu"
        self.yolo_device = "cpu" if self.yolo_force_cpu else base

        try:
            model = YOLO(weights_path)
            rospy.loginfo("Loaded YOLO weights: %s", weights_path)
            rospy.loginfo("YOLO device: %s", self.yolo_device)
            return model
        except Exception as e:
            rospy.logerr("Failed to load YOLO weights at '%s'. Error: %s", weights_path, str(e))
            return None

    def _run_yolo(self, bgr: np.ndarray):
        if self.yolo is None:
            return [], 0.0

        t0 = time.time()
        classes = [0, 8] if self.yolo_only_boat_person else None

        try:
            results = self.yolo.predict(
                source=bgr,
                imgsz=self.yolo_imgsz,
                conf=self.yolo_conf,
                iou=self.yolo_iou,
                max_det=self.yolo_max_det,
                device=0 if self.yolo_device == "cuda" else "cpu",
                half=(self.yolo_half and self.yolo_device == "cuda"),
                classes=classes,
                verbose=False,
            )
            dt = time.time() - t0

            if not results:
                return [], dt
            r0 = results[0]
            if r0.boxes is None or len(r0.boxes) == 0:
                return [], dt

            xyxy = r0.boxes.xyxy.detach().cpu().numpy()
            conf = r0.boxes.conf.detach().cpu().numpy()
            cls = r0.boxes.cls.detach().cpu().numpy().astype(np.int32)
            names = getattr(r0, "names", None)

            dets = []
            for i in range(xyxy.shape[0]):
                x1, y1, x2, y2 = xyxy[i]
                cid = int(cls[i])
                dets.append({
                    "xyxy": (float(x1), float(y1), float(x2), float(y2)),
                    "conf": float(conf[i]),
                    "cls": cid,
                    "name": (names[cid] if isinstance(names, dict) and cid in names else str(cid)),
                })
            return dets, dt
        except Exception as e:
            rospy.logerr("YOLO inference failed: %s", str(e))
            return [], 0.0

    def _draw_yolo(self, img_bgr: np.ndarray, dets: List[dict]) -> np.ndarray:
        out = img_bgr
        for d in dets:
            x1, y1, x2, y2 = d["xyxy"]
            x1 = int(max(0, min(out.shape[1] - 1, round(x1))))
            y1 = int(max(0, min(out.shape[0] - 1, round(y1))))
            x2 = int(max(0, min(out.shape[1] - 1, round(x2))))
            y2 = int(max(0, min(out.shape[0] - 1, round(y2))))

            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)

            label = f"{d['name']} {d['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            y_text = max(0, y1 - th - 6)
            cv2.rectangle(out, (x1, y_text), (x1 + tw + 6, y_text + th + 6), (0, 0, 0), -1)
            cv2.putText(out, label, (x1 + 3, y_text + th + 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        return out

    def _publish(self, header, overlay_bgr: np.ndarray, water_mask_u8: Optional[np.ndarray]):
        try:
            out = self.bridge.cv2_to_imgmsg(overlay_bgr, encoding="bgr8")
            out.header = header
            self.pub_overlay.publish(out)
        except Exception as e:
            rospy.logerr("Publish overlay failed: %s", str(e))

        if water_mask_u8 is not None:
            try:
                mask_msg = self.bridge.cv2_to_imgmsg(water_mask_u8, encoding="mono8")
                mask_msg.header = header
                self.pub_mask.publish(mask_msg)
            except Exception as e:
                rospy.logerr("Publish mask failed: %s", str(e))

    def cb_compressed(self, msg: CompressedImage):
        self.frame_count += 1

        bgr = self._decode_compressed(msg)
        if bgr is None:
            return

        nonwater, water, seg_dt, used_thr = self._infer_masks(bgr)

        if water is None:
            overlay = bgr.copy()
        else:
            overlay = self._make_overlay(bgr, water, seg_dt, used_thr)

        yolo_dt = 0.0
        dets = []
        if self.enable_yolo and self.yolo is not None:
            dets, yolo_dt = self._run_yolo(bgr)
            overlay = self._draw_yolo(overlay, dets)

            if self.put_debug_text:
                cv2.rectangle(overlay, (0, 60), (overlay.shape[1] - 1, 90), (0, 0, 0), -1)
                cv2.putText(
                    overlay,
                    f"yolo={yolo_dt*1000.0:.1f}ms det={len(dets)} dev={self.yolo_device}",
                    (10, 83),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

        if self.frame_count % max(1, self.log_every_n) == 0:
            if water is not None:
                pct = 100.0 * float(np.mean(water > 0))
                rospy.loginfo("water=%.1f%% thr=%.3f seg=%.1fms yolo=%.1fms det=%d",
                              pct, used_thr, seg_dt * 1000.0, yolo_dt * 1000.0, len(dets))
            else:
                rospy.loginfo("seg disabled. yolo=%.1fms det=%d", yolo_dt * 1000.0, len(dets))

        header = getattr(msg, "header", None)
        if header is None:
            class _H:
                pass
            header = _H()
            header.stamp = rospy.Time.now()
            header.frame_id = "camera"

        self._publish(header, overlay, water)


def main():
    rospy.init_node("camera_ai_overlay_node", log_level=rospy.INFO)
    _ = WaterSegOverlayNode()
    rospy.loginfo("camera_ai_overlay_node running (WaterSegNets + YOLOv8 local weights)")
    rospy.spin()


if __name__ == "__main__":
    main()
