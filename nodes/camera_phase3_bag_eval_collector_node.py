#!/usr/bin/env python3
"""
Record Phase 3 bag-eval events: aligned path + prob_reliable + reliable (paired with pending path).

Expects rosparam /phase3_eval/current_bag_id to be set before each rosbag (orchestrator).
Appends one JSON object per scored event to output_dir/events.jsonl.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, Optional

import rospy
from std_msgs.msg import Bool, Float32, String

PARAM_BAG_ID = "/phase3_eval/current_bag_id"


def _default_phase3_root() -> str:
    env = os.environ.get("CAMERA_PHASE3_RESTART", "").strip()
    if env:
        return os.path.abspath(env)
    try:
        import rospkg

        pkg_path = rospkg.RosPack().get_path("4WD_description")
        return os.path.join(pkg_path, "src", "camera", "camera_phase3_restart")
    except Exception:
        here = os.path.dirname(os.path.abspath(__file__))
        return os.path.normpath(os.path.join(here, "..", "camera_phase3_restart"))


def _load_operating_point_meta(root: str) -> Dict[str, Any]:
    path = os.path.join(root, "configs", "active_reliability_operating_point.json")
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            doc = json.load(f)
    except Exception:
        return {}
    policy = doc.get("active_operating_policy") or {}
    return {
        "run_id": doc.get("run_id", ""),
        "decision_threshold": policy.get("decision_threshold"),
        "threshold_criterion": policy.get("default_threshold_criterion", ""),
        "operating_point_relpath": "configs/active_reliability_operating_point.json",
    }


class Phase3BagEvalCollector:
    def __init__(self) -> None:
        self._root = os.path.abspath(str(rospy.get_param("~phase3_project_root", _default_phase3_root())))
        self._out_dir = os.path.abspath(str(rospy.get_param("~output_dir", os.path.join(self._root, "outputs", "bag_eval"))))
        os.makedirs(self._out_dir, mode=0o755, exist_ok=True)
        self._jsonl_path = os.path.join(self._out_dir, str(rospy.get_param("~events_jsonl", "events.jsonl")))

        self._op_meta = _load_operating_point_meta(self._root)

        path_topic = str(rospy.get_param("~aligned_record_path_topic", "/camera/phase3/aligned_record_path"))
        prob_topic = str(rospy.get_param("~prob_topic", "/camera/phase3/prob_reliable"))
        reliable_topic = str(rospy.get_param("~reliable_topic", "/camera/phase3/reliable"))

        self._lock = threading.Lock()
        self._pending: Optional[Dict[str, Any]] = None

        rospy.Subscriber(path_topic, String, self._on_path, queue_size=50)
        rospy.Subscriber(prob_topic, Float32, self._on_prob, queue_size=50)
        rospy.Subscriber(reliable_topic, Bool, self._on_reliable, queue_size=50)

        rospy.loginfo("[phase3_bag_eval] logging to %s", self._jsonl_path)

    def _current_bag_id(self) -> str:
        try:
            v = rospy.get_param(PARAM_BAG_ID, "")
            return str(v).strip() or "unknown"
        except Exception:
            return "unknown"

    def _on_path(self, msg: String) -> None:
        raw = (msg.data or "").strip()
        if not raw:
            return
        with self._lock:
            self._pending = {
                "aligned_path": raw,
                "wall_time_unix": time.time(),
            }

    def _on_prob(self, msg: Float32) -> None:
        with self._lock:
            if self._pending is None:
                return
            if "prob_reliable" in self._pending:
                return
            self._pending["prob_reliable"] = float(msg.data)

    def _on_reliable(self, msg: Bool) -> None:
        with self._lock:
            if self._pending is None:
                return
            if "prob_reliable" not in self._pending:
                return
            row = {
                "bag_id": self._current_bag_id(),
                "wall_time_unix": self._pending["wall_time_unix"],
                "aligned_path": self._pending["aligned_path"],
                "prob_reliable": self._pending["prob_reliable"],
                "reliable": bool(msg.data),
                "run_id": self._op_meta.get("run_id", ""),
                "decision_threshold": self._op_meta.get("decision_threshold"),
                "threshold_criterion": self._op_meta.get("threshold_criterion", ""),
            }
            self._pending = None

        try:
            with open(self._jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        except Exception as exc:  # noqa: BLE001
            rospy.logerr("[phase3_bag_eval] write failed: %s", exc)
            return
        rospy.loginfo(
            "[phase3_bag_eval] event bag=%s prob=%.4f reliable=%s",
            row["bag_id"],
            row["prob_reliable"],
            row["reliable"],
        )


def main() -> None:
    rospy.init_node("camera_phase3_bag_eval_collector", anonymous=False)
    Phase3BagEvalCollector()
    rospy.spin()


if __name__ == "__main__":
    main()
