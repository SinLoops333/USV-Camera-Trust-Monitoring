#!/usr/bin/env python3
"""
Publish filesystem paths to aligned ProposalContextPair JSON files for Phase 3 smoke / replay.

Does not build aligned records—only publishes paths already on disk (explicit file or
proposal_paired_manifest.jsonl rows). Feeds camera_phase3_reliability_node.py via
std_msgs/String on /camera/phase3/aligned_record_path by default.
"""

from __future__ import annotations

import json
import os
import sys
from typing import List

import rospy
from std_msgs.msg import String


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
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(here, "..", "camera_phase3_restart"))


def _resolve_under_root(root: str, path: str) -> str:
    path = path.strip()
    if not path:
        return ""
    return path if os.path.isabs(path) else os.path.normpath(os.path.join(root, path))


def _load_manifest_paths(manifest_abs: str, limit: int) -> List[str]:
    paths: List[str] = []
    with open(manifest_abs, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rel = row.get("aligned_record_path")
            if rel:
                paths.append(str(rel))
            if len(paths) >= limit:
                break
    return paths


DEFAULT_TOPIC = "/camera/phase3/aligned_record_path"


def main() -> None:
    rospy.init_node("camera_phase3_aligned_path_replay_node", anonymous=False)

    root = os.path.abspath(str(rospy.get_param("~phase3_project_root", _default_phase3_project_root())))
    topic = str(rospy.get_param("~aligned_record_path_topic", DEFAULT_TOPIC))
    startup_delay = float(rospy.get_param("~startup_delay", 2.0))
    interval_sec = float(rospy.get_param("~interval_sec", 1.0))

    aligned_json = str(rospy.get_param("~aligned_json", "")).strip()
    manifest_rel = str(rospy.get_param("~manifest_jsonl", "")).strip()
    limit = int(rospy.get_param("~manifest_limit", 10))

    paths: List[str] = []
    if aligned_json:
        paths = [_resolve_under_root(root, aligned_json)]
    elif manifest_rel:
        manifest_abs = _resolve_under_root(root, manifest_rel)
        if not os.path.isfile(manifest_abs):
            rospy.logfatal("manifest not found: %s", manifest_abs)
            sys.exit(1)
        paths = _load_manifest_paths(manifest_abs, max(1, limit))
    else:
        rospy.logfatal("Set ~aligned_json or ~manifest_jsonl (non-empty).")
        sys.exit(1)

    if not paths:
        rospy.logfatal("No paths to publish (empty manifest or missing aligned_record_path keys).")
        sys.exit(1)

    pub = rospy.Publisher(topic, String, queue_size=10, latch=False)
    rospy.loginfo(
        "[phase3_replay] phase3_project_root=%s topic=%s n_paths=%d interval=%.3fs",
        root,
        topic,
        len(paths),
        interval_sec,
    )

    rospy.sleep(rospy.Duration(startup_delay))
    for i, rel_or_abs in enumerate(paths):
        if rospy.is_shutdown():
            break
        apath = _resolve_under_root(root, rel_or_abs)
        if not os.path.isfile(apath):
            rospy.logwarn("[phase3_replay] skip missing [%d/%d]: %s", i + 1, len(paths), apath)
            continue
        pub.publish(String(apath))
        rospy.loginfo("[phase3_replay] published [%d/%d]: %s", i + 1, len(paths), apath)
        if i + 1 < len(paths) and interval_sec > 0.0:
            rospy.sleep(rospy.Duration(interval_sec))

    rospy.loginfo("[phase3_replay] done (%d publish attempts); spinning (Ctrl-C to exit)", len(paths))
    rospy.spin()


if __name__ == "__main__":
    main()
