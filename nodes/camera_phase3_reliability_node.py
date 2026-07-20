#!/usr/bin/env python3
"""
Thin ROS 1 bridge to the packaged Phase 3 reliability runtime (no duplicated model logic).

Subscribes to std_msgs/String messages containing the absolute or package-relative filesystem
path to one aligned ProposalContextPair JSON (same files as Phase 3 offline scoring).

Publishes:
  ~prob_topic   (std_msgs/Float32)  p(reliable)
  ~reliable_topic (std_msgs/Bool)   decision at packaged calibrated threshold (not 0.5)

PackagedReliabilityRuntime is constructed once; stderr banner + rospy.loginfo record policy.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import rospy
from std_msgs.msg import Bool, Float32, String


def _default_phase3_project_root() -> str:
    env = os.environ.get("CAMERA_PHASE3_RESTART", "").strip()
    if env:
        return os.path.abspath(env)
    try:
        import rospkg

        pkg_path = rospkg.RosPack().get_path("4WD_description")
        return os.path.join(pkg_path, "src", "camera", "camera_phase3_restart")
    except Exception:
        pass
    # Source checkout: this file is src/camera/nodes/…
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, "..", "camera_phase3_restart"))


def _ensure_phase3_on_path(phase3_root: str) -> None:
    if phase3_root not in sys.path:
        sys.path.insert(0, phase3_root)


DEFAULT_ALIGNED_PATH_TOPIC = "/camera/phase3/aligned_record_path"
DEFAULT_PROB_TOPIC = "/camera/phase3/prob_reliable"
DEFAULT_RELIABLE_TOPIC = "/camera/phase3/reliable"


class CameraPhase3ReliabilityNode:
    def __init__(self) -> None:
        phase3_root = str(rospy.get_param("~phase3_project_root", _default_phase3_project_root()))
        phase3_root = os.path.abspath(phase3_root)
        if not os.path.isdir(phase3_root):
            rospy.logfatal(
                "[phase3_reliability] phase3_project_root is not a directory: %s "
                "(set ~phase3_project_root or CAMERA_PHASE3_RESTART; rospkg needs 4WD_description)",
                phase3_root,
            )
            raise SystemExit(1)
        _ensure_phase3_on_path(phase3_root)

        from runtime.packaged_reliability_entry import (  # noqa: E402
            open_packaged_reliability,
            score_aligned_record,
        )

        self._score_aligned_record = score_aligned_record

        op_raw = rospy.get_param("~operating_point", "")
        operating_point: Optional[str] = None
        if isinstance(op_raw, str) and op_raw.strip():
            operating_point = op_raw.strip()
        device = str(rospy.get_param("~device", "cpu"))

        self._rt = open_packaged_reliability(
            operating_point,
            device=device,
            project_root=phase3_root,
        )

        rospy.loginfo("[phase3_reliability] === packaged policy (see also stderr banner) ===")
        rospy.loginfo("[phase3_reliability] operating_point: %s", self._rt.operating_point_path)
        rospy.loginfo("[phase3_reliability] checkpoint: %s", self._rt.checkpoint_path)
        rospy.loginfo(
            "[phase3_reliability] packaged_checkpoint_selection_criterion: %s",
            self._rt.packaged_checkpoint_selection_criterion,
        )
        rospy.loginfo(
            "[phase3_reliability] checkpoint_file.selection: %s",
            str(self._rt._checkpoint_payload.get("selection", "")),
        )
        rospy.loginfo("[phase3_reliability] threshold_criterion: %s", self._rt.threshold_criterion)
        rospy.loginfo("[phase3_reliability] decision_threshold: %s", self._rt.threshold)
        rospy.loginfo("[phase3_reliability] run_id: %s", self._rt.run_id)

        in_topic = str(rospy.get_param("~aligned_record_path_topic", DEFAULT_ALIGNED_PATH_TOPIC))
        self._pub_prob = rospy.Publisher(
            str(rospy.get_param("~prob_topic", DEFAULT_PROB_TOPIC)),
            Float32,
            queue_size=10,
            latch=True,
        )
        self._pub_reliable = rospy.Publisher(
            str(rospy.get_param("~reliable_topic", DEFAULT_RELIABLE_TOPIC)),
            Bool,
            queue_size=10,
            latch=True,
        )
        rospy.Subscriber(in_topic, String, self._on_aligned_path, queue_size=10)
        rospy.loginfo("[phase3_reliability] subscribed: %s", in_topic)

    def _on_aligned_path(self, msg: String) -> None:
        raw = (msg.data or "").strip()
        if not raw:
            return
        path = raw if os.path.isabs(raw) else os.path.join(self._rt.project_root, raw)
        if not os.path.isfile(path):
            rospy.logwarn_throttle(5.0, "[phase3_reliability] missing file: %s", path)
            return
        try:
            out = self._score_aligned_record(self._rt, path)
        except Exception as exc:  # noqa: BLE001 — surface any parse/torch error
            rospy.logerr("[phase3_reliability] score failed: %s", exc)
            return
        self._pub_prob.publish(Float32(float(out["prob_reliable"])))
        self._pub_reliable.publish(Bool(bool(out["reliable"])))


def main() -> None:
    rospy.init_node("camera_phase3_reliability_node", anonymous=False)
    CameraPhase3ReliabilityNode()
    rospy.spin()


if __name__ == "__main__":
    main()
