#!/usr/bin/env python3
import os
import json
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import rospy
from std_msgs.msg import String, Float32MultiArray, UInt32, Float32

from trust_utils import parse_schema, median_iqr


def parse_fit_scores(s: str) -> Tuple[str, float, Dict[str, float]]:
    best_name = ""
    best = -1.0
    scores = {}
    for part in (s or "").split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        k, v = part.split(":", 1)
        k = k.strip()
        try:
            vv = float(v.strip())
        except Exception:
            continue
        scores[k] = vv
        if vv > best:
            best = vv
            best_name = k
    return best_name, best, scores

class DriftProfileBuilder:
    def __init__(self):
        _here = os.path.dirname(os.path.abspath(__file__))
        self.phase2 = os.path.expanduser(rospy.get_param("~phase2_dir", _here))
        self.outputs = os.path.join(self.phase2, "outputs")
        self.profiles_dir = rospy.get_param("~profiles_dir", os.path.join(self.outputs, "profiles"))
        os.makedirs(self.profiles_dir, exist_ok=True)

        # drift detection
        self.drift_fit_min = float(rospy.get_param("~drift_fit_min", 0.70))
        self.drift_hold_sec = float(rospy.get_param("~drift_hold_sec", 8.0))

        # safe-to-learn gates
        self.max_alarm_level_for_build = int(rospy.get_param("~max_alarm_level_for_build", 1))
        self.max_x_missing = float(rospy.get_param("~max_x_missing", 0.05))

        # calibration
        self.calib_samples = int(rospy.get_param("~calib_samples", 300))
        self.iqr_floor = float(rospy.get_param("~iqr_floor", 0.02))

        # topics
        self.schema_topic = rospy.get_param("~schema_topic", "/camera/ai_metrics_schema")
        self.vec_topic = rospy.get_param("~vec_topic", "/camera/ai_metrics_vec")
        self.fit_topic = rospy.get_param("~fit_topic", "/camera/profile_fit_scores")
        self.alarm_level_topic = rospy.get_param("~alarm_level_topic", "/camera/alarm_level")
        self.x_missing_topic = rospy.get_param("~x_missing_topic", "/camera/x_missing_frac")

        # state
        self.schema_fields: List[str] = []
        self.latest_metrics: Dict[str, float] = {}
        self.latest_best_fit = 0.0
        self.latest_best_name = ""
        self.alarm_level = 0
        self.x_missing = 0.0

        self.drift_start_t = None

        self.building = False
        self.candidate_name = ""
        self.buf = defaultdict(list)
        self.count = 0

        # outputs
        self.pub_status = rospy.Publisher("/camera/drift_build_status", String, queue_size=10)

        rospy.Subscriber(self.schema_topic, String, self.on_schema, queue_size=10)
        rospy.Subscriber(self.vec_topic, Float32MultiArray, self.on_vec, queue_size=10)
        rospy.Subscriber(self.fit_topic, String, self.on_fit, queue_size=10)
        rospy.Subscriber(self.alarm_level_topic, UInt32, self.on_alarm_level, queue_size=10)
        rospy.Subscriber(self.x_missing_topic, Float32, self.on_x_missing, queue_size=10)

        self.timer = rospy.Timer(rospy.Duration(0.5), self.on_timer)

        rospy.loginfo("camera_drift_profile_builder running. profiles_dir=%s", self.profiles_dir)

    def on_schema(self, msg: String):
        fields = parse_schema(msg.data)
        if fields:
            self.schema_fields = fields

    def on_vec(self, msg: Float32MultiArray):
        if not self.schema_fields:
            return
        vec = list(msg.data)
        if len(vec) != len(self.schema_fields):
            return
        self.latest_metrics = {k: float(v) for k, v in zip(self.schema_fields, vec)}

        # if building, collect
        if self.building:
            for k, v in self.latest_metrics.items():
                self.buf[k].append(float(v))
            self.count += 1

            if self.count >= self.calib_samples:
                self.finish_candidate()

    def on_fit(self, msg: String):
        best_name, best_fit, _ = parse_fit_scores(msg.data)
        if best_fit >= 0.0:
            self.latest_best_fit = float(best_fit)
            self.latest_best_name = best_name

    def on_alarm_level(self, msg: UInt32):
        self.alarm_level = int(msg.data)

    def on_x_missing(self, msg: Float32):
        self.x_missing = float(msg.data)

    def safe_to_build(self) -> bool:
        if self.alarm_level > self.max_alarm_level_for_build:
            return False
        if self.x_missing > self.max_x_missing:
            return False
        return True

    def start_candidate(self):
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.candidate_name = f"candidate_{ts}"
        self.buf = defaultdict(list)
        self.count = 0
        self.building = True
        self.pub_status.publish(String(f"START {self.candidate_name}"))

    def finish_candidate(self):
        # compute robust baselines over ALL schema keys
        baseline_med = {}
        baseline_iqr = {}
        for k, arr in self.buf.items():
            if not arr:
                continue
            med, iqr = median_iqr(arr)
            baseline_med[k] = float(med)
            baseline_iqr[k] = float(max(iqr, self.iqr_floor))

        out = {
            "calib_done": True,
            "calib_count": int(self.calib_samples),
            "baseline_med": baseline_med,
            "baseline_iqr": baseline_iqr,
            "ema_med": dict(baseline_med),
            "ema_iqr": dict(baseline_iqr),
            "schema_fields": list(self.schema_fields),
        }

        path = os.path.join(self.profiles_dir, f"{self.candidate_name}.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=2, sort_keys=True)

        self.pub_status.publish(String(f"DONE {self.candidate_name} -> {path}"))
        self.building = False
        self.candidate_name = ""
        self.buf = defaultdict(list)
        self.count = 0
        self.drift_start_t = None

    def on_timer(self, _evt):
        if self.building:
            self.pub_status.publish(String(f"BUILDING {self.candidate_name} count={self.count}/{self.calib_samples}"))
            return

        # drift detection: best_fit too low for long enough
        if self.latest_best_fit < self.drift_fit_min:
            if self.drift_start_t is None:
                self.drift_start_t = time.time()
            dur = time.time() - self.drift_start_t
            self.pub_status.publish(String(f"DRIFT_SUSPECT fit={self.latest_best_fit:.3f} dur={dur:.1f}s best={self.latest_best_name}"))
            if dur >= self.drift_hold_sec and self.safe_to_build():
                self.start_candidate()
        else:
            self.drift_start_t = None
            self.pub_status.publish(String(f"OK fit={self.latest_best_fit:.3f} best={self.latest_best_name}"))

def main():
    rospy.init_node("camera_drift_profile_builder", anonymous=False)
    DriftProfileBuilder()
    rospy.spin()

if __name__ == "__main__":
    main()
