#!/usr/bin/env python3
"""
Publishes live camera AI metrics without custom ROS messages.

Outputs:
  /camera/ai_metrics_schema  (std_msgs/String)  field names (CSV header)
  /camera/ai_metrics_vec     (std_msgs/Float32MultiArray) numeric values in that order

This avoids message_generation, which fails because your package name is illegal (starts with digit / uppercase).
"""

import json
import os
import time
import math
from typing import Optional, Tuple, List, Dict, Any

import numpy as np
import cv2
import rospy
import torch

from sensor_msgs.msg import Image
from std_msgs.msg import String, Float32MultiArray, MultiArrayDimension
from cv_bridge import CvBridge
import message_filters

from reliability_streams import load_detection_groups, summarize_detections


DEFAULT_INPUT_TOPIC = "/center_camera/image_color_ai"
DEFAULT_MASK_TOPIC = "/center_camera/water_mask"
DEFAULT_SCHEMA_TOPIC = "/camera/ai_metrics_schema"
DEFAULT_VEC_TOPIC = "/camera/ai_metrics_vec"
DEFAULT_DET_DIAG_TOPIC = "/camera/detection_diagnostics"


def _default_package_config(rel: str) -> str:
    try:
        import rospkg

        pkg_path = rospkg.RosPack().get_path("4WD_description")
        return os.path.join(pkg_path, "src", "camera", "config", rel)
    except Exception:
        here = os.path.dirname(os.path.abspath(__file__))
        return os.path.normpath(os.path.join(here, "..", "config", rel))


def iou_mask(a_u8: np.ndarray, b_u8: np.ndarray) -> float:
    a = a_u8 > 0
    b = b_u8 > 0
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def iou_box(a, b) -> float:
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


class MetricsPublisherVec:
    def __init__(self):
        self.bridge = CvBridge()

        self.input_topic = str(rospy.get_param("~input_topic", DEFAULT_INPUT_TOPIC)).strip()
        self.mask_topic = str(rospy.get_param("~mask_topic", DEFAULT_MASK_TOPIC)).strip()
        self.schema_topic = str(rospy.get_param("~schema_topic", DEFAULT_SCHEMA_TOPIC)).strip()
        self.vec_topic = str(rospy.get_param("~vec_topic", DEFAULT_VEC_TOPIC)).strip()

        self.sync_slop = float(rospy.get_param("~sync_slop", 0.08))
        self.queue_size = int(rospy.get_param("~queue_size", 20))

        self.enable_yolo = bool(rospy.get_param("~enable_yolo", True))
        self.yolo_weights = str(rospy.get_param("~yolo_weights", "")).strip()  # optional absolute path
        self.yolo_force_cpu = bool(rospy.get_param("~yolo_force_cpu", False))
        self.yolo_imgsz = int(rospy.get_param("~yolo_imgsz", 640))
        self.yolo_conf = float(rospy.get_param("~yolo_conf", 0.25))
        self.yolo_iou = float(rospy.get_param("~yolo_iou", 0.45))
        self.yolo_max_det = int(rospy.get_param("~yolo_max_det", 50))
        self.yolo_half = bool(rospy.get_param("~yolo_half", True))
        self.yolo_only_boat_person = bool(rospy.get_param("~yolo_only_boat_person", False))

        self.detection_grouping_enabled = bool(rospy.get_param("~detection_grouping_enabled", False))
        self.detection_groups_yaml = str(
            rospy.get_param("~detection_groups_yaml", _default_package_config("detection_groups_phase1.yaml"))
        ).strip()
        self.detection_diagnostics_topic = str(
            rospy.get_param("~detection_diagnostics_topic", DEFAULT_DET_DIAG_TOPIC)
        ).strip()
        self._det_groups: List[Dict[str, Any]] = []
        if self.detection_grouping_enabled:
            self._det_groups = load_detection_groups(self.detection_groups_yaml)
            if not self._det_groups:
                rospy.logwarn(
                    "detection_grouping_enabled but no groups loaded from %s; scores will be zero.",
                    self.detection_groups_yaml,
                )

        self.prev_mask = None
        self.prev_boat_box = None
        self.prev_t = None
        self.shore_ema = 0.0
        self.prev_shore_y = None

        self.yolo = None
        self.yolo_device = "cpu"
        if self.enable_yolo:
            self.yolo = self._load_yolo()

        self.schema_pub = rospy.Publisher(self.schema_topic, String, queue_size=1, latch=True)
        self.vec_pub = rospy.Publisher(self.vec_topic, Float32MultiArray, queue_size=10)
        self.det_diag_pub = None
        if self.detection_diagnostics_topic:
            self.det_diag_pub = rospy.Publisher(self.detection_diagnostics_topic, String, queue_size=10)

        # Field order (schema)
        self.fields = [
            "ros_time",
            "frame_dt_ms",
            "img_w",
            "img_h",
            "water_frac",
            "nonwater_frac",
            "shore_y",
            "shore_valid",
            "shore_std_ema",
            "water_largest_cc_frac",
            "water_cc_count",
            "water_edge_density",
            "mask_iou_prev",
            "mask_flip_frac",
            "mask_ms",
            "yolo_ms",
            "det_total",
            "det_boat",
            "boat_best_conf",
            "boat_best_area_frac",
            "boat_best_cx_norm",
            "boat_best_cy_norm",
            "boat_center_dist_norm",
            "boat_best_aspect",
            "boat_best_water_overlap",
            "boat_track_iou_prev",
            # Phase 1 — append only (detection stream awareness); zeros if grouping disabled
            "det_marine_weighted_score",
            "det_top_priority_weight",
            "det_priority_bitmask",
        ]

        self.schema_pub.publish(String(data=",".join(self.fields)))

        sub_img = message_filters.Subscriber(self.input_topic, Image)
        sub_mask = message_filters.Subscriber(self.mask_topic, Image)
        ats = message_filters.ApproximateTimeSynchronizer(
            [sub_img, sub_mask],
            queue_size=self.queue_size,
            slop=self.sync_slop,
        )
        ats.registerCallback(self.cb)

        rospy.loginfo("=== MetricsPublisherVec ===")
        rospy.loginfo("input_topic : %s", self.input_topic)
        rospy.loginfo("mask_topic  : %s", self.mask_topic)
        rospy.loginfo("vec_topic   : %s", self.vec_topic)
        rospy.loginfo("schema_topic: %s", self.schema_topic)
        rospy.loginfo("YOLO enabled: %s", self.enable_yolo)
        rospy.loginfo("detection_grouping_enabled: %s", self.detection_grouping_enabled)

    def _load_yolo(self):
        try:
            from ultralytics import YOLO
        except Exception as e:
            rospy.logerr("ultralytics not installed. pip install ultralytics. %s", str(e))
            return None

        if not self.yolo_weights:
            rospy.logwarn("~yolo_weights not set; YOLO will be disabled.")
            return None
        if not os.path.exists(self.yolo_weights):
            rospy.logerr("YOLO weights not found: %s", self.yolo_weights)
            return None

        base = "cuda" if torch.cuda.is_available() else "cpu"
        self.yolo_device = "cpu" if self.yolo_force_cpu else base

        try:
            m = YOLO(self.yolo_weights)
            rospy.loginfo("Loaded YOLO weights: %s", self.yolo_weights)
            rospy.loginfo("YOLO device: %s", self.yolo_device)
            return m
        except Exception as e:
            rospy.logerr("Failed to load YOLO: %s", str(e))
            return None

    def _mask_metrics(self, mask_u8: np.ndarray) -> Dict[str, float]:
        t0 = time.time()
        h, w = mask_u8.shape
        water = mask_u8 > 0

        water_frac = float(water.mean())
        nonwater_frac = 1.0 - water_frac

        # shoreline heuristic
        frac_by_row = water.mean(axis=1)
        shore_y = -1
        for i in range(h - 2, 1, -1):
            if frac_by_row[i] < 0.5 <= frac_by_row[i + 1]:
                shore_y = i
                break
        shore_valid = 1.0 if shore_y > 0 else 0.0

        if shore_valid > 0:
            if self.prev_shore_y is not None:
                d = abs(float(shore_y) - float(self.prev_shore_y))
                alpha = 0.10
                self.shore_ema = (1.0 - alpha) * self.shore_ema + alpha * d
            self.prev_shore_y = shore_y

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
        if self.prev_mask is not None and self.prev_mask.shape == mask_u8.shape:
            mask_iou_prev = iou_mask(mask_u8, self.prev_mask)
            flips = (mask_u8 > 0) ^ (self.prev_mask > 0)
            mask_flip_frac = float(flips.mean())
        self.prev_mask = mask_u8.copy()

        mask_ms = (time.time() - t0) * 1000.0

        return {
            "water_frac": water_frac,
            "nonwater_frac": nonwater_frac,
            "shore_y": float(shore_y),
            "shore_valid": float(shore_valid),
            "shore_std_ema": float(self.shore_ema),
            "water_largest_cc_frac": water_largest_cc_frac,
            "water_cc_count": float(cc_count),
            "water_edge_density": water_edge_density,
            "mask_iou_prev": float(mask_iou_prev),
            "mask_flip_frac": float(mask_flip_frac),
            "mask_ms": float(mask_ms),
        }

    def _run_yolo(self, bgr: np.ndarray):
        if self.yolo is None:
            return [], 0.0

        import torch  # already imported, but safe

        t0 = time.time()
        classes = [0, 8] if self.yolo_only_boat_person else None

        try:
            res = self.yolo.predict(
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
            if not res:
                return [], dt_ms
            r0 = res[0]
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
                dets.append(
                    {"xyxy": (float(x1), float(y1), float(x2), float(y2)), "conf": float(conf[i]), "cls": cid, "name": name}
                )
            return dets, dt_ms
        except Exception as e:
            rospy.logerr("YOLO inference failed: %s", str(e))
            return [], 0.0

    def _yolo_metrics(self, dets, h, w, mask_u8, yolo_ms):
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

            roi = mask_u8[y1i:y2i, x1i:x2i]
            if roi.size > 0:
                boat_best_water_overlap = float((roi > 0).mean())

            box = (x1i, y1i, x2i, y2i)
            if self.prev_boat_box is not None:
                boat_track_iou_prev = iou_box(box, self.prev_boat_box)
            self.prev_boat_box = box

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

    def _detection_group_metrics(self, dets: List[dict]) -> Dict[str, float]:
        if not self.detection_grouping_enabled or not self._det_groups:
            return {
                "det_marine_weighted_score": 0.0,
                "det_top_priority_weight": 0.0,
                "det_priority_bitmask": 0.0,
            }
        wsum, top_pri, bitmask, counts = summarize_detections(dets, self._det_groups)
        if self.det_diag_pub is not None:
            try:
                payload = {
                    "det_total": len(dets),
                    "det_marine_weighted_score": wsum,
                    "det_top_priority_weight": top_pri,
                    "det_priority_bitmask": int(bitmask),
                    "counts_by_group": counts,
                }
                self.det_diag_pub.publish(String(data=json.dumps(payload, sort_keys=True)))
            except Exception:
                pass
        return {
            "det_marine_weighted_score": float(wsum),
            "det_top_priority_weight": float(top_pri),
            "det_priority_bitmask": float(bitmask),
        }

    def cb(self, img_msg: Image, mask_msg: Image):
        # decode
        try:
            bgr = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding="bgr8")
        except Exception:
            return
        try:
            mask = self.bridge.imgmsg_to_cv2(mask_msg, desired_encoding="mono8")
        except Exception:
            return
        if mask is None or bgr is None:
            return

        now = rospy.Time.now().to_sec()
        frame_dt_ms = 0.0 if self.prev_t is None else float((now - self.prev_t) * 1000.0)
        self.prev_t = now

        h, w = int(bgr.shape[0]), int(bgr.shape[1])

        m = self._mask_metrics(mask)
        dets, yolo_ms = ([], 0.0)
        if self.enable_yolo:
            dets, yolo_ms = self._run_yolo(bgr)
        y = self._yolo_metrics(dets, h, w, mask, yolo_ms)
        dg = self._detection_group_metrics(dets)

        values = {
            "ros_time": float(now),
            "frame_dt_ms": float(frame_dt_ms),
            "img_w": float(w),
            "img_h": float(h),
            **m,
            **y,
            **dg,
        }

        vec = [float(values.get(k, 0.0)) for k in self.fields]

        msg = Float32MultiArray()
        dim = MultiArrayDimension()
        dim.label = "camera_ai_metrics"
        dim.size = len(vec)
        dim.stride = len(vec)
        msg.layout.dim = [dim]
        msg.data = vec

        self.vec_pub.publish(msg)


if __name__ == "__main__":
    rospy.init_node("camera_ai_metrics_publisher_vec", anonymous=False)
    MetricsPublisherVec()
    rospy.spin()

