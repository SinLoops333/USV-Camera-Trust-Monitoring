#!/usr/bin/env bash
# Replay USV benchmark bags into Phase 3 live producer defaults (CompressedImage).
# Usage: ./rosbag_play_center_camera.sh /path/to/file.bag [rate]
set -euo pipefail
BAG=${1:?"usage: $0 /path/to/file.bag [rate]"}
RATE=${2:-0.5}
exec rosbag play "$BAG" -r "$RATE" --topics /center_camera/image_color/compressed
