#!/usr/bin/env python3
import os
import json
import time
from typing import Dict, List, Optional, Tuple

import rospy
from std_msgs.msg import String, Float32MultiArray, UInt32

from trust_utils import safe_float, fit_score


def _load_profile_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


class CameraBaselineAdaptManager:
    def __init__(self):
        self.profiles_dir = rospy.get_param("~profiles_dir", "")
        self.use_all_schema = bool(rospy.get_param("~use_all_schema", True))
        self.min_switch_interval_s = float(rospy.get_param("~min_switch_interval_s", 5.0))
        self.switch_margin = float(rospy.get_param("~switch_margin", 0.05))
        self.score_publish_hz = float(rospy.get_param("~score_publish_hz", 5.0))

        self.schema_fields: List[str] = []
        self.latest_metrics: Dict[str, float] = {}

        self.active_profile: str = ""
        self._active_since = 0.0
        self._last_switch_msg = ""

        self.alarm_level = 0
        self.alarm_reason = 0

        self.profiles: Dict[str, dict] = {}
        self._load_profiles()

        # Publishers
        self.pub_fit_scores = rospy.Publisher("/camera/profile_fit_scores", String, queue_size=10)
        self.pub_switch = rospy.Publisher("/camera/profile_switch", String, queue_size=10)
        self.pub_active = rospy.Publisher("/camera/active_profile", String, queue_size=10)

        # Subscribers
        self.sub_schema = rospy.Subscriber("/camera/ai_metrics_schema", String, self._on_schema, queue_size=10)
        self.sub_vec = rospy.Subscriber("/camera/ai_metrics_vec", Float32MultiArray, self._on_vec, queue_size=10)

        # IMPORTANT: these MUST match the trust node type (UInt32)
        self.sub_alarm_level = rospy.Subscriber("/camera/alarm_level", UInt32, self._on_alarm_level, queue_size=10)
        self.sub_alarm_reason = rospy.Subscriber("/camera/alarm_reason", UInt32, self._on_alarm_reason, queue_size=10)

        # Timer publish loop
        period = 1.0 / max(1.0, self.score_publish_hz)
        self.timer = rospy.Timer(rospy.Duration(period), self._on_timer)

        rospy.loginfo("camera_baseline_adapt_manager ready. profiles=%d use_all_schema=%s",
                      len(self.profiles), str(self.use_all_schema))

    def _load_profiles(self):
        self.profiles = {}
        if not self.profiles_dir:
            rospy.logwarn("No profiles_dir provided.")
            return
        if not os.path.isdir(self.profiles_dir):
            rospy.logwarn("profiles_dir does not exist: %s", self.profiles_dir)
            return

        for fn in sorted(os.listdir(self.profiles_dir)):
            if not fn.endswith(".json"):
                continue
            name = os.path.splitext(fn)[0]
            path = os.path.join(self.profiles_dir, fn)
            try:
                d = _load_profile_json(path)
                # basic validity
                if (d.get("baseline_med") is None) or (d.get("baseline_iqr") is None):
                    rospy.logwarn("Profile %s missing baseline fields: %s", name, path)
                self.profiles[name] = d
            except Exception as e:
                rospy.logwarn("Failed to load profile %s: %s", path, str(e))

        # pick an initial active profile
        if not self.active_profile and self.profiles:
            self.active_profile = list(sorted(self.profiles.keys()))[0]
            self._active_since = time.time()

    def _on_alarm_level(self, msg: UInt32):
        self.alarm_level = int(msg.data)

    def _on_alarm_reason(self, msg: UInt32):
        self.alarm_reason = int(msg.data)

    def _on_schema(self, msg: String):
        s = msg.data.strip()
        self.schema_fields = [x.strip() for x in s.split(",") if x.strip()]

    def _on_vec(self, msg: Float32MultiArray):
        if not self.schema_fields:
            return
        vec = list(msg.data)
        if len(vec) != len(self.schema_fields):
            rospy.logwarn_throttle(2.0, "schema/vec mismatch: %d vs %d", len(self.schema_fields), len(vec))
            return
        self.latest_metrics = {k: float(v) for k, v in zip(self.schema_fields, vec)}

    def _choose_profile(self) -> Tuple[Optional[str], Dict[str, float]]:
        if not self.profiles or not self.schema_fields or not self.latest_metrics:
            return None, {}

        scores: Dict[str, float] = {}
        for name, prof in self.profiles.items():
            scores[name] = fit_score(self.schema_fields, self.latest_metrics, prof, self.use_all_schema)

        best = max(scores.keys(), key=lambda k: scores[k])
        return best, scores

    def _on_timer(self, _evt):
        best, scores = self._choose_profile()
        if best is None:
            return

        # publish scores sorted high to low
        s_sorted = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        msg = ", ".join([f"{k}:{v:.3f}" for k, v in s_sorted])
        self.pub_fit_scores.publish(String(msg))

        # decide switching
        now = time.time()
        cur = self.active_profile
        if cur not in scores:
            cur = best

        cur_score = scores.get(cur, 0.0)
        best_score = scores.get(best, 0.0)
        margin = best_score - cur_score

        # hysteresis and minimum switch interval
        can_switch_time = (now - self._active_since) >= self.min_switch_interval_s
        should_switch = (best != cur) and (margin >= self.switch_margin) and can_switch_time

        if should_switch:
            self._last_switch_msg = f"{cur}->{best} margin={margin:.3f} cur={cur_score:.3f} new={best_score:.3f}"
            self.active_profile = best
            self._active_since = now
            self.pub_switch.publish(String(self._last_switch_msg))
        else:
            # publish empty unless you want spam
            self.pub_switch.publish(String(""))

        self.pub_active.publish(String(self.active_profile))


def main():
    rospy.init_node("camera_baseline_adapt_manager", anonymous=False)
    CameraBaselineAdaptManager()
    rospy.spin()


if __name__ == "__main__":
    main()
