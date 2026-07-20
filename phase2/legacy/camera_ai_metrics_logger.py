#!/usr/bin/env python3
"""
camera_ai_metrics_logger.py

Logs WaterSeg mask metrics + YOLOv8 detection metrics to an Excel file.

FIXED:
- Subscribes to sensor_msgs/Image for ~input_topic (because your overlay publishes Image).
- Still subscribes to sensor_msgs/Image for ~mask_topic.
- Uses message_filters ApproximateTimeSynchronizer on (Image, Image).

Params:
  ~input_topic  (sensor_msgs/Image) default: /center_camera/image_color_ai2
  ~mask_topic   (sensor_msgs/Image mono8) default: /center_camera/water_mask
  ~xlsx_path    default: <script_dir>/camera_ai_metrics.xlsx
"""

import os
import time
import math
from typing import Optional, Tuple, List, Dict

import numpy as np
import cv2
import rospy
import torch

from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import message_filters

from openpyxl import Workbook, load_workbook
from openpyxl.utils import get_column_letter


DEFAULT_INPUT_TOPIC = "/center_camera/image_color_ai2"
DEFAULT_MASK_TOPIC = "/center_camera/water_mask"

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_XLSX = os.path.join(_HERE, "camera_ai_metrics.xlsx")


def iou_box(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = float(area_a + area_b - inter)
    if denom <= 0:
        return 0.0
    return float(inter) / denom


def iou_mask(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    a = a_u8 > 0
    b = b_u8 > 0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(inter) / float(union)


class ExcelLogger:
    def __init__(self, path: str):
        self.path = path
        self.wb = None
        self.ws = None
        self.ws_sum = None
        self.headers = []
        self.row_count = 0
        self._init_workbook()

    def _init_workbook(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

        if os.path.exists(self.path):
            try:
                self.wb = load_workbook(self.path)
                self.ws = self.wb["metrics"] if "metrics" in self.wb.sheetnames else self.wb.active
                if self.ws.title != "metrics":
                    self.ws.title = "metrics"
                self.ws_sum = self.wb["summary"] if "summary" in self.wb.sheetnames else self.wb.create_sheet("summary")
                self.headers = [c.value for c in self.ws[1]]
                self.row_count = self.ws.max_row
                rospy.loginfo("Loaded existing xlsx: %s (rows=%d)", self.path, self.row_count)
                return
            except Exception as e:
                rospy.logwarn("Failed to load existing xlsx, creating new. Error: %s", str(e))

        self.wb = Workbook()
        self.ws = self.wb.active
        self.ws.title = "metrics"
        self.ws_sum = self.wb.create_sheet("summary")
        self.headers = []
        self.row_count = 0
        self._save()

    def set_headers_if_needed(self, headers: List[str]):
        if self.headers:
            return
        self.headers = headers
        self.ws.append(self.headers)
        self.row_count = 1

        for i, h in enumerate(self.headers, start=1):
            col = get_column_letter(i)
            self.ws.column_dimensions[col].width = max(12, min(28, len(str(h)) + 2))

        self._save()

    def append_row(self, values: List):
        self.ws.append(values)
        self.row_count += 1

    def write_summary(self, summary_rows: List[Tuple[str, float]]):
        self.ws_sum.delete_rows(1, self.ws_sum.max_row)
        self.ws_sum.append(["metric", "value"])
        for k, v in summary_rows:
            self.ws_sum.append([k, v])

    def save(self):
        self._save()

    def _save(self):
        try:
            self.wb.save(self.path)
        except Exception as e:
            rospy.logerr("Failed saving xlsx: %s", str(e))


class CameraAIMetricsNode:
    def __init__(self):
        self.bridge = CvBridge()

        # Topics (Image + Image)
        self.input_topic = str(rospy.get_param("~input_topic", DEFAULT_INPUT_TOPIC)).strip()
        self.mask_topic = str(rospy.get_param("~mask_topic", DEFAULT_MASK_TOPIC)).strip()

        self.xlsx_path = str(rospy.get_param("~xlsx_path", DEFAULT_XLSX)).strip()
        self.flush_every_n = int(rospy.get_param("~flush_every_n", 30))

        # YOLO params
        self.enable_yolo = bool(rospy.get_param("~enable_yolo", True))
        self.yolo_model = str(rospy.get_param("~yolo_model", "yolov8n")).strip().lower()
        self.yolo_weights_dir = str(
            rospy.get_param("~yolo_weights_dir", os.path.join(_HERE, "yolo"))
        ).strip()
        self.yolo_force_cpu = bool(rospy.get_param("~yolo_force_cpu", False))
        self.yolo_imgsz = int(rospy.get_param("~yolo_imgsz", 640))
        self.yolo_conf = float(rospy.get_param("~yolo_conf", 0.25))
        self.yolo_iou = float(rospy.get_param("~yolo_iou", 0.45))
        self.yolo_max_det = int(rospy.get_param("~yolo_max_det", 50))
        self.yolo_half = bool(rospy.get_param("~yolo_half", True))
        self.yolo_only_boat_person = bool(rospy.get_param("~yolo_only_boat_person", False))

        self.sync_slop = float(rospy.get_param("~sync_slop", 0.08))

        self.logger = ExcelLogger(self.xlsx_path)

        self.prev_mask_u8 = None
        self.prev_boat_box = None
        self.prev_frame_t = None
        self.shore_ema = None
        self._prev_shore_y = None

        # rolling summary
        self.count = 0
        self.sum_yolo_ms = 0.0
        self.sum_mask_ms = 0.0
        self.sum_water_frac = 0.0
        self.sum_det_boat = 0.0
        self.sum_boat_conf = 0.0
        self.sum_boat_track_iou = 0.0
        self.sum_mask_iou_prev = 0.0

        # YOLO init
        self.yolo = None
        self.yolo_device = "cpu"
        if self.enable_yolo:
            self.yolo = self._load_yolo_local()

        rospy.loginfo("=== CameraAIMetricsNode (Image+Mask) ===")
        rospy.loginfo("Input topic (Image): %s", self.input_topic)
        rospy.loginfo("Mask topic  (Image): %s", self.mask_topic)
        rospy.loginfo("XLSX path:          %s", self.xlsx_path)

        self._init_headers()

        sub_img = message_filters.Subscriber(self.input_topic, Image)
        sub_mask = message_filters.Subscriber(self.mask_topic, Image)
        ats = message_filters.ApproximateTimeSynchronizer([sub_img, sub_mask], queue_size=20, slop=self.sync_slop)
        ats.registerCallback(self.cb)

    def _init_headers(self):
        headers = [
            "ros_time", "frame_dt_ms", "img_w", "img_h",
            "water_frac", "nonwater_frac", "shore_y", "shore_valid", "shore_std_ema",
            "water_largest_cc_frac", "water_cc_count", "water_edge_density",
            "mask_iou_prev", "mask_flip_frac", "mask_ms",
            "yolo_ms", "det_total", "det_boat", "boat_best_conf", "boat_best_area_frac",
            "boat_best_cx_norm", "boat_best_cy_norm", "boat_center_dist_norm",
            "boat_best_aspect", "boat_best_water_overlap", "boat_track_iou_prev",
        ]
        self.logger.set_headers_if_needed(headers)

    # ---------- decoding ----------
    def _decode_image_bgr(self, msg: Image) -> Optional[np.ndarray]:
        try:
            bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            return bgr
        except Exception as e:
            rospy.logerr("Decode Image->bgr8 failed: %s", str(e))
            return None

    def _imgmsg_to_mask_u8(self, msg: Image) -> Optional[np.ndarray]:
        try:
            mask = self.bridge.imgmsg_to_cv2(msg, desired_encoding="mono8")
            if mask is None:
                return None
            if mask.dtype != np.uint8:
                mask = mask.astype(np.uint8)
            return mask
        except Exception as e:
            rospy.logerr("Mask decode failed: %s", str(e))
            return None

    # ---------- mask metrics ----------
    def _shoreline_from_mask(self, water_mask_u8: np.ndarray):
        h, _w = water_mask_u8.shape
        frac = (water_mask_u8 > 0).mean(axis=1)
        shore = -1
        for i in range(h - 2, 1, -1):
            if frac[i] < 0.5 <= frac[i + 1]:
                shore = i
                break
        return shore, (shore > 0)

    def _mask_metrics(self, water_mask_u8: np.ndarray) -> Dict[str, float]:
        t0 = time.time()

        h, w = water_mask_u8.shape
        water = water_mask_u8 > 0
        water_frac = float(water.mean())
        nonwater_frac = 1.0 - water_frac

        shore_y, shore_valid = self._shoreline_from_mask(water_mask_u8)

        if shore_valid:
            if self.shore_ema is None:
                self.shore_ema = 0.0
            if self._prev_shore_y is not None:
                d = abs(float(shore_y) - float(self._prev_shore_y))
                alpha = 0.10
                self.shore_ema = (1.0 - alpha) * self.shore_ema + alpha * d
            self._prev_shore_y = shore_y

        water_u8 = (water.astype(np.uint8) * 255)
        num, _labels, stats, _ = cv2.connectedComponentsWithStats(water_u8, connectivity=8)
        cc_count = max(0, int(num - 1))
        largest_cc = 0
        if num > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            largest_cc = int(areas.max()) if len(areas) else 0
        water_largest_cc_frac = float(largest_cc) / float(h * w) if h * w > 0 else 0.0

        edges = cv2.Canny(water_u8, 50, 150)
        water_edge_density = float((edges > 0).mean())

        mask_iou_prev = 0.0
        mask_flip_frac = 0.0
        if self.prev_mask_u8 is not None and self.prev_mask_u8.shape == water_mask_u8.shape:
            mask_iou_prev = iou_mask(water_mask_u8, self.prev_mask_u8)
            flips = (water_mask_u8 > 0) ^ (self.prev_mask_u8 > 0)
            mask_flip_frac = float(flips.mean())
        self.prev_mask_u8 = water_mask_u8.copy()

        dt_ms = (time.time() - t0) * 1000.0

        return {
            "water_frac": water_frac,
            "nonwater_frac": nonwater_frac,
            "shore_y": float(shore_y),
            "shore_valid": 1.0 if shore_valid else 0.0,
            "shore_std_ema": float(self.shore_ema) if self.shore_ema is not None else 0.0,
            "water_largest_cc_frac": water_largest_cc_frac,
            "water_cc_count": float(cc_count),
            "water_edge_density": water_edge_density,
            "mask_iou_prev": mask_iou_prev,
            "mask_flip_frac": mask_flip_frac,
            "mask_ms": dt_ms,
        }

    # ---------- YOLO ----------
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
            rospy.logerr("Failed to import ultralytics. Install with: python3 -m pip install ultralytics. Error: %s", str(e))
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
            rospy.logerr("Failed to load YOLO weights. Error: %s", str(e))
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
            dt_ms = (time.time() - t0) * 1000.0

            if not results:
                return [], dt_ms
            r0 = results[0]
            if r0.boxes is None or len(r0.boxes) == 0:
                return [], dt_ms

            xyxy = r0.boxes.xyxy.detach().cpu().numpy()
            conf = r0.boxes.conf.detach().cpu().numpy()
            cls = r0.boxes.cls.detach().cpu().numpy().astype(np.int32)
            names = getattr(r0, "names", None)

            dets = []
            for i in range(xyxy.shape[0]):
                x1, y1, x2, y2 = xyxy[i]
                cid = int(cls[i])
                name = (names[cid] if isinstance(names, dict) and cid in names else str(cid))
                dets.append({
                    "xyxy": (float(x1), float(y1), float(x2), float(y2)),
                    "conf": float(conf[i]),
                    "cls": cid,
                    "name": name,
                })
            return dets, dt_ms
        except Exception as e:
            rospy.logerr("YOLO inference failed: %s", str(e))
            return [], 0.0

    def _yolo_metrics(self, dets: List[dict], bgr_shape: Tuple[int, int, int], water_mask_u8: np.ndarray, yolo_ms: float):
        h, w = bgr_shape[0], bgr_shape[1]
        img_area = float(h * w) if h * w > 0 else 1.0

        det_total = int(len(dets))
        boat_dets = [d for d in dets if (d.get("cls", -1) == 8) or (str(d.get("name", "")).lower() == "boat")]
        det_boat = int(len(boat_dets))

        boat_best_conf = 0.0
        boat_best_area_frac = 0.0
        boat_best_cx_norm = 0.0
        boat_best_cy_norm = 0.0
        boat_center_dist_norm = 0.0
        boat_best_aspect = 0.0
        boat_best_water_overlap = 0.0
        boat_track_iou_prev = 0.0

        best_box_int = None

        if det_boat > 0:
            boat_dets.sort(key=lambda d: d["conf"], reverse=True)
            b = boat_dets[0]
            boat_best_conf = float(b["conf"])

            x1, y1, x2, y2 = b["xyxy"]
            x1i = int(max(0, min(w - 1, round(x1))))
            y1i = int(max(0, min(h - 1, round(y1))))
            x2i = int(max(0, min(w - 1, round(x2))))
            y2i = int(max(0, min(h - 1, round(y2))))

            if x2i < x1i:
                x1i, x2i = x2i, x1i
            if y2i < y1i:
                y1i, y2i = y2i, y1i

            bw = max(1, x2i - x1i)
            bh = max(1, y2i - y1i)
            area = float(bw * bh)
            boat_best_area_frac = area / img_area

            cx = x1i + 0.5 * bw
            cy = y1i + 0.5 * bh
            boat_best_cx_norm = float(cx) / float(w) if w > 0 else 0.0
            boat_best_cy_norm = float(cy) / float(h) if h > 0 else 0.0

            dx = boat_best_cx_norm - 0.5
            dy = boat_best_cy_norm - 0.5
            boat_center_dist_norm = float(math.sqrt(dx * dx + dy * dy) / math.sqrt(0.5 * 0.5 + 0.5 * 0.5))

            boat_best_aspect = float(bw) / float(bh) if bh > 0 else 0.0

            roi = water_mask_u8[y1i:y2i, x1i:x2i]
            if roi.size > 0:
                boat_best_water_overlap = float((roi > 0).mean())

            best_box_int = (x1i, y1i, x2i, y2i)

            if self.prev_boat_box is not None and best_box_int is not None:
                boat_track_iou_prev = iou_box(best_box_int, self.prev_boat_box)

            self.prev_boat_box = best_box_int
        else:
            self.prev_boat_box = None

        return {
            "yolo_ms": float(yolo_ms),
            "det_total": float(det_total),
            "det_boat": float(det_boat),
            "boat_best_conf": float(boat_best_conf),
            "boat_best_area_frac": float(boat_best_area_frac),
            "boat_best_cx_norm": float(boat_best_cx_norm),
            "boat_best_cy_norm": float(boat_best_cy_norm),
            "boat_center_dist_norm": float(boat_center_dist_norm),
            "boat_best_aspect": float(boat_best_aspect),
            "boat_best_water_overlap": float(boat_best_water_overlap),
            "boat_track_iou_prev": float(boat_track_iou_prev),
        }

    # ---------- summary ----------
    def _update_summary(self, m: Dict[str, float]):
        self.count += 1
        self.sum_yolo_ms += float(m.get("yolo_ms", 0.0))
        self.sum_mask_ms += float(m.get("mask_ms", 0.0))
        self.sum_water_frac += float(m.get("water_frac", 0.0))
        self.sum_det_boat += float(m.get("det_boat", 0.0))
        self.sum_boat_conf += float(m.get("boat_best_conf", 0.0))
        self.sum_boat_track_iou += float(m.get("boat_track_iou_prev", 0.0))
        self.sum_mask_iou_prev += float(m.get("mask_iou_prev", 0.0))

    def _write_summary_sheet(self):
        n = max(1, self.count)
        rows = [
            ("frames", float(self.count)),
            ("mean_yolo_ms", self.sum_yolo_ms / n),
            ("mean_mask_ms", self.sum_mask_ms / n),
            ("mean_water_frac", self.sum_water_frac / n),
            ("mean_boat_count", self.sum_det_boat / n),
            ("mean_boat_best_conf", self.sum_boat_conf / n),
            ("mean_boat_track_iou_prev", self.sum_boat_track_iou / n),
            ("mean_mask_iou_prev", self.sum_mask_iou_prev / n),
        ]
        self.logger.write_summary(rows)

    # ---------- callback ----------
    def cb(self, img_msg: Image, mask_msg: Image):
        bgr = self._decode_image_bgr(img_msg)
        if bgr is None:
            return

        water_mask_u8 = self._imgmsg_to_mask_u8(mask_msg)
        if water_mask_u8 is None:
            return

        now_t = img_msg.header.stamp.to_sec() if hasattr(img_msg, "header") else rospy.Time.now().to_sec()

        frame_dt_ms = 0.0
        if self.prev_frame_t is not None:
            frame_dt_ms = max(0.0, (now_t - self.prev_frame_t) * 1000.0)
        self.prev_frame_t = now_t

        mm = self._mask_metrics(water_mask_u8)

        dets = []
        yolo_ms = 0.0
        if self.enable_yolo and self.yolo is not None:
            dets, yolo_ms = self._run_yolo(bgr)

        ym = self._yolo_metrics(dets, bgr.shape, water_mask_u8, yolo_ms)

        row = [
            float(now_t),
            float(frame_dt_ms),
            float(bgr.shape[1]),
            float(bgr.shape[0]),

            float(mm["water_frac"]),
            float(mm["nonwater_frac"]),
            float(mm["shore_y"]),
            float(mm["shore_valid"]),
            float(mm["shore_std_ema"]),
            float(mm["water_largest_cc_frac"]),
            float(mm["water_cc_count"]),
            float(mm["water_edge_density"]),
            float(mm["mask_iou_prev"]),
            float(mm["mask_flip_frac"]),
            float(mm["mask_ms"]),

            float(ym["yolo_ms"]),
            float(ym["det_total"]),
            float(ym["det_boat"]),
            float(ym["boat_best_conf"]),
            float(ym["boat_best_area_frac"]),
            float(ym["boat_best_cx_norm"]),
            float(ym["boat_best_cy_norm"]),
            float(ym["boat_center_dist_norm"]),
            float(ym["boat_best_aspect"]),
            float(ym["boat_best_water_overlap"]),
            float(ym["boat_track_iou_prev"]),
        ]

        self.logger.append_row(row)
        self._update_summary({**mm, **ym})

        if self.count % max(1, self.flush_every_n) == 0:
            self._write_summary_sheet()
            self.logger.save()
            rospy.loginfo(
                "Logged %d frames. water=%.1f%% boats=%d yolo=%.1fms mask=%.1fms saved=%s",
                self.count,
                100.0 * mm["water_frac"],
                int(ym["det_boat"]),
                ym["yolo_ms"],
                mm["mask_ms"],
                self.xlsx_path
            )


def main():
    rospy.init_node("camera_ai_metrics_logger", log_level=rospy.INFO)
    _ = CameraAIMetricsNode()
    rospy.loginfo("camera_ai_metrics_logger running (Image input)")
    rospy.spin()


if __name__ == "__main__":
    main()
