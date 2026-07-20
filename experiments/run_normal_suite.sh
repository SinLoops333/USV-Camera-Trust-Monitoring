#!/usr/bin/env bash
set -euo pipefail

source ~/catkin_ws/devel/setup.bash
rosparam set use_sim_time true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAMERA_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BASE="$CAMERA_ROOT/outputs"
BAGS_DIR=~/bags/usv/newbags_2021

mkdir -p "$BASE/csv" "$BASE/state"

# NORMAL SET (exclude dusk_party_glare)
BAGS=(dusk_barge dusk_mooring move_pass_launch night_bridge night_tanker)

for b in "${BAGS[@]}"; do
  echo "=============================="
  echo "RUN: $b"
  echo "=============================="

  CSV="$BASE/csv/live_${b}.csv"
  STATE="$BASE/state/state_live_${b}.json"

  AUX_ACTIVE="$BASE/csv/aux_${b}_active_profile.csv"
  AUX_SWITCH="$BASE/csv/aux_${b}_profile_switch.csv"
  AUX_CAUSES="$BASE/csv/aux_${b}_curve_top_causes.csv"

  rm -f "$CSV" "$STATE" "$AUX_ACTIVE" "$AUX_SWITCH" "$AUX_CAUSES"

  # Aux topic logging
  rostopic echo -p /camera/active_profile   > "$AUX_ACTIVE" 2>/dev/null & P1=$!
  rostopic echo -p /camera/profile_switch   > "$AUX_SWITCH" 2>/dev/null & P2=$!
  rostopic echo -p /camera/curve_top_causes > "$AUX_CAUSES" 2>/dev/null & P3=$!

  # Launch pipeline
  roslaunch 4WD_description camera_phase2_pipeline.launch \
    phenomenon:=newbags \
    level:="$b" \
    out_csv:="$CSV" \
    state_path:="$STATE" \
    calib_samples:=120 \
    learn_enabled:=false \
    enable_overlay:=true \
    enable_metrics:=true \
    enable_profile_manager:=true \
    enable_trust:=true \
    enable_safety:=true \
    enable_drift_builder:=false \
    >/tmp/phase2_eval_${b}.log 2>&1 &

  LPID=$!
  sleep 3

  # Play bag at 3x speed
  rosbag play -r 3 --clock --quiet "$BAGS_DIR/${b}.bag"

  sleep 1

  # Stop everything for this bag
  kill "$LPID" >/dev/null 2>&1 || true
  kill "$P1" "$P2" "$P3" >/dev/null 2>&1 || true
  sleep 1

  echo "WROTE: $CSV"
done

echo "DONE normal suite."
