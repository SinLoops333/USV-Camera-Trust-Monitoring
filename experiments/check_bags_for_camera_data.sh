#!/usr/bin/env bash
set -euo pipefail

source ~/catkin_ws/devel/setup.bash

BAGS_DIR=~/bags/usv/newbags_2021
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAMERA_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUTDIR="$CAMERA_ROOT/outputs"
REPORT="$OUTDIR/reports/bag_camera_topic_report.txt"
GOOD="$OUTDIR/reports/good_bags.txt"
BAD="$OUTDIR/reports/bad_bags.txt"

mkdir -p "$(dirname "$REPORT")"
: > "$REPORT"
: > "$GOOD"
: > "$BAD"

BAGS=(
  dusk_barge.bag
  dusk_mooring.bag
  dusk_party_glare.bag
  move_pass_launch.bag
  night_bridge.bag
  night_tanker.bag
)

# Expected (from your pipeline)
IMG_CANDIDATES=(
  "/center_camera/image_color_ai"
  "/center_camera/image_color"
  "/center_camera/image_raw"
  "/camera/image_raw"
  "/camera/color/image_raw"
)
MASK_CANDIDATES=(
  "/center_camera/water_mask"
  "/water_mask"
  "/camera/water_mask"
)

echo "Bag camera topic report" >> "$REPORT"
echo "Generated: $(date)" >> "$REPORT"
echo "BAGS_DIR: $BAGS_DIR" >> "$REPORT"
echo "" >> "$REPORT"

get_topic_type_and_count() {
  local yaml="$1"
  local topic="$2"

  # Find the block where topic matches, then grab type and messages
  # Works with rosbag info --yaml format.
  local type
  local msgs
  type=$(echo "$yaml" | awk -v t="$topic" '
    $0 ~ "topic: "t {found=1}
    found && $1=="type:" {print $2; exit}
  ')
  msgs=$(echo "$yaml" | awk -v t="$topic" '
    $0 ~ "topic: "t {found=1}
    found && $1=="messages:" {print $2; exit}
  ')
  echo "${type:-} ${msgs:-}"
}

pick_first_present_topic() {
  local yaml="$1"; shift
  local -a candidates=("$@")
  local t
  for t in "${candidates[@]}"; do
    if echo "$yaml" | grep -qF "topic: $t"; then
      echo "$t"
      return 0
    fi
  done
  echo ""
  return 1
}

for b in "${BAGS[@]}"; do
  p="$BAGS_DIR/$b"
  echo "==== $b ====" >> "$REPORT"

  if [[ ! -f "$p" ]]; then
    echo "MISSING FILE: $p" >> "$REPORT"
    echo "$b" >> "$BAD"
    echo "" >> "$REPORT"
    continue
  fi

  yaml="$(rosbag info --yaml "$p" 2>/dev/null || true)"

  # Duration line parsing (secs)
  dur=$(echo "$yaml" | awk '
    $1=="duration:" {print $2; exit}
  ' | sed 's/s$//')
  # Some rosbag versions show duration as "123.45s" already, above handles.

  img_topic="$(pick_first_present_topic "$yaml" "${IMG_CANDIDATES[@]}")"
  mask_topic="$(pick_first_present_topic "$yaml" "${MASK_CANDIDATES[@]}")"

  echo "duration_s: ${dur:-unknown}" >> "$REPORT"

  if [[ -n "$img_topic" ]]; then
    read -r img_type img_msgs < <(get_topic_type_and_count "$yaml" "$img_topic")
    echo "IMAGE: present topic=$img_topic type=${img_type:-?} msgs=${img_msgs:-?}" >> "$REPORT"
  else
    echo "IMAGE: MISSING (no known image topic found)" >> "$REPORT"
  fi

  if [[ -n "$mask_topic" ]]; then
    read -r mask_type mask_msgs < <(get_topic_type_and_count "$yaml" "$mask_topic")
    echo "MASK:  present topic=$mask_topic type=${mask_type:-?} msgs=${mask_msgs:-?}" >> "$REPORT"
  else
    echo "MASK:  MISSING (no known mask topic found)" >> "$REPORT"
  fi

  # Verdict:
  # - If no image topic at all, bag is BAD for our pipeline.
  # - Mask is optional depending on how that bag was recorded, but if missing we flag WARN.
  if [[ -z "$img_topic" ]]; then
    echo "VERDICT: BAD (no camera image stream)" >> "$REPORT"
    echo "$b" >> "$BAD"
  else
    if [[ -z "$mask_topic" ]]; then
      echo "VERDICT: GOOD-WARN (image ok, mask missing)" >> "$REPORT"
    else
      echo "VERDICT: GOOD" >> "$REPORT"
    fi
    echo "$b" >> "$GOOD"
  fi

  echo "" >> "$REPORT"
done

echo "Wrote report: $REPORT"
echo "Good list:    $GOOD"
echo "Bad list:     $BAD"
