#!/usr/bin/env python3
"""Extract decoded frames from ROS1 bags into PNGs + manifest.jsonl."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, Iterator, Tuple


def _load_yaml(path: str) -> Dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _iter_bag_messages(bag_path: str, topic: str):
    import rosbag

    with rosbag.Bag(bag_path, "r") as bag:
        for _, msg, t in bag.read_messages(topics=[topic]):
            # rosbag often yields dynamically generated message classes; duck-type.
            if not hasattr(msg, "data") or not hasattr(msg, "format"):
                continue
            yield msg, t


def _decode_jpeg(msg) -> "Any":
    import cv2
    import numpy as np

    arr = np.frombuffer(msg.data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = _load_yaml(args.config)
    root = _project_root()
    bags_dir = os.path.expanduser(cfg["bags_dir"])
    topic = str(cfg["image_topic"])
    stride = max(1, int(cfg.get("stride", 1)))
    cap = int(cfg.get("max_frames_per_bag", 0))
    out_rel = cfg.get("out_dir", "data/frames")
    out_dir = out_rel if os.path.isabs(out_rel) else os.path.join(root, out_rel)
    os.makedirs(out_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.jsonl")

    import cv2

    total = 0
    with open(manifest_path, "w", encoding="utf-8") as mf:
        for b in cfg.get("bags", []):
            name = b if str(b).endswith(".bag") else f"{b}.bag"
            bag_path = os.path.join(bags_dir, name)
            stem = os.path.splitext(name)[0]
            bag_out = os.path.join(out_dir, stem)
            os.makedirs(bag_out, exist_ok=True)

            if not os.path.isfile(bag_path):
                rec = {"error": "missing_bag", "bag": stem, "path": bag_path}
                mf.write(json.dumps(rec) + "\n")
                continue

            kept = 0
            idx = 0
            for msg, t in _iter_bag_messages(bag_path, topic):
                if idx % stride != 0:
                    idx += 1
                    continue
                if cap > 0 and kept >= cap:
                    break
                bgr = _decode_jpeg(msg)
                if bgr is None:
                    idx += 1
                    continue
                fname = f"frame_{kept:06d}.png"
                fpath = os.path.join(bag_out, fname)
                cv2.imwrite(fpath, bgr)
                stamp = float(t.to_sec())
                rec = {
                    "bag": stem,
                    "bag_path": bag_path,
                    "topic": topic,
                    "seq_in_bag_extract": kept,
                    "ros_time_sec": stamp,
                    "frame_path": os.path.relpath(fpath, root),
                }
                mf.write(json.dumps(rec) + "\n")
                kept += 1
                idx += 1
                total += 1

    print(f"Wrote manifest: {manifest_path} ({total} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
