#!/usr/bin/env bash
set -euo pipefail

source ~/catkin_ws/devel/setup.bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAMERA_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BASE="$CAMERA_ROOT/outputs"
BAGS_DIR=~/bags/usv/newbags_2021

OUT="$BASE/reports/newbags_topic_check.txt"
mkdir -p "$(dirname "$OUT")"

BAGS=(
  dusk_barge.bag
  dusk_mooring.bag
  dusk_party_glare.bag
  move_pass_launch.bag
  night_bridge.bag
  night_tanker.bag
)

REQ1="/camera/ai_metrics_schema"
REQ2="/camera/ai_metrics_vec"

echo "newbags topic compatibility check" > "$OUT"
echo "Generated: $(date)" >> "$OUT"
echo "BAGS_DIR: $BAGS_DIR" >> "$OUT"
echo "" >> "$OUT"

for b in "${BAGS[@]}"; do
  p="$BAGS_DIR/$b"
  echo "==== $b ====" >> "$OUT"

  if [[ ! -f "$p" ]]; then
    echo "MISSING FILE: $p" >> "$OUT"
    echo "" >> "$OUT"
    continue
  fi

  YAML="$(rosbag info --yaml "$p" 2>/dev/null || true)"

  if echo "$YAML" | grep -qF "topic: $REQ1"; then
    t1=$(echo "$YAML" | awk -v t="$REQ1" '
      $0 ~ "topic: "t {found=1}
      found && $1=="type:" {print $2; exit}
    ')
    echo "OK: $REQ1 type=$t1" >> "$OUT"
  else
    echo "FAIL: missing $REQ1" >> "$OUT"
  fi

  if echo "$YAML" | grep -qF "topic: $REQ2"; then
    t2=$(echo "$YAML" | awk -v t="$REQ2" '
      $0 ~ "topic: "t {found=1}
      found && $1=="type:" {print $2; exit}
    ')
    echo "OK: $REQ2 type=$t2" >> "$OUT"
  else
    echo "FAIL: missing $REQ2" >> "$OUT"
  fi

  echo "" >> "$OUT"
done

echo "Wrote: $OUT"
