#!/usr/bin/env python3
"""Inspect ROS1 bags for duration, compression, and camera-related topics."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Any, Dict, List


def _load_yaml(path: str) -> Dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _rosbag_yaml(bag_path: str) -> str:
    env = os.environ.copy()
    # Ensure common ROS paths if user forgot to source in shell
    for setup in ("/opt/ros/noetic/setup.bash",):
        pass
    proc = subprocess.run(
        ["rosbag", "info", "--yaml", bag_path],
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        return ""
    return proc.stdout


def _parse_topics(yaml_text: str) -> List[Dict[str, Any]]:
    topics: List[Dict[str, Any]] = []
    lines = yaml_text.splitlines()
    in_topics = False
    cur: Dict[str, Any] = {}
    for line in lines:
        if line.strip() == "topics:":
            in_topics = True
            continue
        if not in_topics:
            continue
        if line.startswith("    - topic:"):
            if cur:
                topics.append(cur)
            cur = {"topic": line.split(":", 1)[1].strip().lstrip()}
        elif in_topics and cur and line.startswith("      type:"):
            cur["type"] = line.split(":", 1)[1].strip()
        elif in_topics and cur and line.startswith("      messages:"):
            cur["messages"] = int(line.split(":", 1)[1].strip())
        elif in_topics and line.strip() and not line.startswith(" " * 4):
            break
    if cur:
        topics.append(cur)
    return topics


def _header_field(yaml_text: str, key: str) -> str:
    for line in yaml_text.splitlines():
        if line.startswith(f"{key}:"):
            return line.split(":", 1)[1].strip()
    return ""


def inspect_one(bag_path: str) -> Dict[str, Any]:
    ytxt = _rosbag_yaml(bag_path)
    if not ytxt:
        return {
            "path": bag_path,
            "error": "rosbag info failed (source /opt/ros/noetic/setup.bash?)",
        }
    topics = _parse_topics(ytxt)
    camish = [t for t in topics if any(k in t.get("topic", "") for k in ("camera", "image"))]
    center_compressed = next(
        (t for t in topics if t.get("topic") == "/center_camera/image_color/compressed"),
        None,
    )
    dur = _header_field(ytxt, "duration")
    indexed = _header_field(ytxt, "indexed")
    return {
        "path": bag_path,
        "duration_s": dur,
        "indexed": indexed,
        "messages_total": _header_field(ytxt, "messages"),
        "center_compressed": center_compressed,
        "camera_related_topics": camish,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = _load_yaml(args.config)
    bags_dir = os.path.expanduser(cfg["bags_dir"])
    out_report = cfg.get("inspect_report", "reference_notes/bag_inspect_report.json")
    if not os.path.isabs(out_report):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        out_report = os.path.join(root, out_report)

    rows = []
    for b in cfg.get("bags", []):
        name = b if str(b).endswith(".bag") else f"{b}.bag"
        path = os.path.join(bags_dir, name)
        rows.append(inspect_one(path))

    os.makedirs(os.path.dirname(out_report), exist_ok=True)
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump({"bags_dir": bags_dir, "bags": rows}, f, indent=2)
    print(f"Wrote {out_report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
