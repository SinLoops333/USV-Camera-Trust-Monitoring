#!/usr/bin/env python3
"""
DEPRECATED — use camera_baseline_adapt_manager.py instead.

This module duplicates profile-selection functionality that is already provided
by camera_baseline_adapt_manager.py (the active node in the pipeline launch).
It is kept only for reference and will be moved to a legacy directory during
the folder restructuring phase.
"""
import os
import json
import time
from typing import Dict, List, Tuple

import rospy
from std_msgs.msg import String, Float32MultiArray

from trust_utils import safe_float, parse_schema, boat_present


class CameraProfileSelector:
    """
    Uses profile_baseline_med/profile_baseline_iqr if present.
    Falls back to baseline_med/baseline_iqr otherwise.

    Publishes:
      /camera/profile_fit_scores (String)
      /camera/profile_state_path (String)
      /camera/profile_switch (String)
      /camera/active_profile (String)
    """

    def __init__(self):
        self.schema_topic = rospy.get_param("~schema_topic", "/camera/ai_metrics_schema")
        self.vec_topic = rospy.get_param("~vec_topic", "/camera/ai_metrics_vec")
        self.profiles_dir = rospy.get_param("~profiles_dir", "")
        if not self.profiles_dir:
            raise RuntimeError("~profiles_dir is required")

        self.fit_k = float(rospy.get_param("~fit_k", 1.0))
        self.max_abs_z = float(rospy.get_param("~max_abs_z", 6.0))

        self.switch_margin = float(rospy.get_param("~switch_margin", 0.03))
        self.switch_hold_frames = int(rospy.get_param("~switch_hold_frames", 3))
        self.min_switch_interval_sec = float(rospy.get_param("~min_switch_interval_sec", 0.5))

        self.boat_det_min = float(rospy.get_param("~boat_det_min", 0.05))
        self.boat_conf_min = float(rospy.get_param("~boat_conf_min", 0.05))
        self.track_iou_min = float(rospy.get_param("~track_iou_min", 0.01))

        self.pub_fit_scores = rospy.Publisher("/camera/profile_fit_scores", String, queue_size=10)
        self.pub_profile_path = rospy.Publisher("/camera/profile_state_path", String, queue_size=10)
        self.pub_profile_switch = rospy.Publisher("/camera/profile_switch", String, queue_size=10)
        self.pub_active_profile = rospy.Publisher("/camera/active_profile", String, queue_size=10)

        self._schema_fields: List[str] = []
        self._last_vec: List[float] = []

        self.profiles = self._load_profiles(self.profiles_dir)
        if not self.profiles:
            raise RuntimeError(f"No profiles found in {self.profiles_dir}")

        first = sorted(self.profiles.keys())[0]
        self.active_name = first
        self.active_path = self.profiles[first]["path"]
        self._hold = 0
        self._last_switch_t = time.time()
        self.pub_profile_path.publish(String(self.active_path))
        self.pub_active_profile.publish(String(self.active_name))
        self.pub_profile_switch.publish(String(f"startup: set {self.active_name}"))

        rospy.Subscriber(self.schema_topic, String, self._on_schema, queue_size=10)
        rospy.Subscriber(self.vec_topic, Float32MultiArray, self._on_vec, queue_size=10)

        rospy.loginfo(f"profile selector ready. profiles={list(self.profiles.keys())}")

    def _load_profiles(self, d: str) -> Dict[str, Dict]:
        out = {}
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".json"):
                continue
            path = os.path.join(d, fn)
            name = os.path.splitext(fn)[0]
            try:
                st = json.load(open(path, "r"))

                # prefer profile baselines if present
                pbm = st.get("profile_baseline_med", None)
                pbi = st.get("profile_baseline_iqr", None)

                bm = pbm if isinstance(pbm, dict) and pbm else st.get("baseline_med", {})
                bi = pbi if isinstance(pbi, dict) and pbi else st.get("baseline_iqr", {})

                if not isinstance(bm, dict) or not isinstance(bi, dict) or len(bm) == 0:
                    rospy.logwarn(f"skip {path}: no usable baseline dicts")
                    continue

                out[name] = {"path": path, "bm": bm, "bi": bi}
            except Exception as e:
                rospy.logwarn(f"skip {path}: {e}")
        return out

    def _on_schema(self, msg: String) -> None:
        f = parse_schema(msg.data)
        if f:
            self._schema_fields = f

    def _on_vec(self, msg: Float32MultiArray) -> None:
        if not self._schema_fields:
            return
        vec = list(msg.data)
        if len(vec) != len(self._schema_fields):
            return
        self._last_vec = vec
        self._step()

    def _metrics(self) -> Dict[str, float]:
        return {k: safe_float(v) for k, v in zip(self._schema_fields, self._last_vec)}

    def _boat_valid(self, m: Dict[str, float]) -> bool:
        return boat_present(
            m,
            det_min=self.boat_det_min,
            conf_min=self.boat_conf_min,
            iou_min=self.track_iou_min,
        )

    def _fit_score(self, bm: Dict[str, float], bi: Dict[str, float], m: Dict[str, float]) -> float:
        boat_ok = self._boat_valid(m)

        zs = []
        # use intersection of baseline keys with inbound metrics
        for k in bm.keys():
            if k not in bi:
                continue
            if k.startswith("boat_") and not boat_ok:
                continue
            if k not in m:
                continue
            med = safe_float(bm.get(k, 0.0))
            iqr = max(safe_float(bi.get(k, 0.0)), 1e-6)
            x = safe_float(m.get(k, med))
            z = abs((x - med) / iqr)
            if z > self.max_abs_z:
                z = self.max_abs_z
            zs.append(z)

        if not zs:
            return 0.0

        mean_abs_z = sum(zs) / float(len(zs))
        score = float(pow(2.718281828, -mean_abs_z / max(self.fit_k, 1e-6)))
        return score

    def _step(self) -> None:
        m = self._metrics()

        scores: List[Tuple[str, float]] = []
        for name, obj in self.profiles.items():
            s = self._fit_score(obj["bm"], obj["bi"], m)
            scores.append((name, s))
        scores.sort(key=lambda x: x[1], reverse=True)

        self.pub_fit_scores.publish(String(", ".join([f"{n}:{v:.3f}" for n, v in scores])))

        best_name, best_score = scores[0]
        cur_name = self.active_name
        cur_score = dict(scores).get(cur_name, 0.0)

        self.pub_active_profile.publish(String(cur_name))

        now = time.time()
        if (now - self._last_switch_t) < self.min_switch_interval_sec:
            return

        if best_name != cur_name and best_score > (cur_score + self.switch_margin):
            self._hold += 1
            if self._hold >= self.switch_hold_frames:
                old = self.active_name
                self.active_name = best_name
                self.active_path = self.profiles[best_name]["path"]
                self._hold = 0
                self._last_switch_t = now

                self.pub_profile_path.publish(String(self.active_path))
                self.pub_active_profile.publish(String(self.active_name))
                self.pub_profile_switch.publish(
                    String(f"{old}->{best_name} margin={best_score-cur_score:.3f} cur={cur_score:.3f} new={best_score:.3f}")
                )
        else:
            self._hold = 0


def main():
    rospy.init_node("camera_profile_selector", anonymous=False)
    CameraProfileSelector()
    rospy.spin()


if __name__ == "__main__":
    main()
