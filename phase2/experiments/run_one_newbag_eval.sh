#!/usr/bin/env bash
set -euo pipefail

source ~/catkin_ws/devel/setup.bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAMERA_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUTDIR="$CAMERA_ROOT/outputs"
BASE="$CAMERA_ROOT/outputs"
BAGS_DIR=~/bags/usv/newbags_2021

export PYTHONPATH="$CAMERA_ROOT/lib:${PYTHONPATH:-}"

BAG="${1:-}"
if [[ -z "$BAG" ]]; then
  echo "Usage: $0 <bagfile.bag>"
  exit 2
fi

BAG_PATH="$BAGS_DIR/$BAG"
if [[ ! -f "$BAG_PATH" ]]; then
  echo "Missing bag: $BAG_PATH"
  exit 1
fi

STEM="$(basename "$BAG" .bag)"

CSV_OUT="$BASE/csv/live_${STEM}.csv"
STATE_OUT="$BASE/state/state_live_${STEM}.json"

AUX_ACTIVE="$BASE/csv/aux_${STEM}_active_profile.csv"
AUX_SWITCH="$BASE/csv/aux_${STEM}_profile_switch.csv"
AUX_CAUSES="$BASE/csv/aux_${STEM}_curve_top_causes.csv"

mkdir -p "$BASE/csv" "$BASE/state"

rm -f "$CSV_OUT" "$STATE_OUT" "$AUX_ACTIVE" "$AUX_SWITCH" "$AUX_CAUSES"

# kill leftovers
pkill -f "roscore" >/dev/null 2>&1 || true
pkill -f "camera_baseline_adapt_manager.py" >/dev/null 2>&1 || true
pkill -f "camera_adaptive_trust_node_vec.py" >/dev/null 2>&1 || true
pkill -f "rostopic echo -p /camera/active_profile" >/dev/null 2>&1 || true
pkill -f "rostopic echo -p /camera/profile_switch" >/dev/null 2>&1 || true
pkill -f "rostopic echo -p /camera/curve_top_causes" >/dev/null 2>&1 || true

roscore >/tmp/roscore_${STEM}.log 2>&1 &
ROSCORE_PID=$!
sleep 1

rosparam set use_sim_time true

rosrun 4WD_description nodes/camera_baseline_adapt_manager.py \
  _profiles_dir:="$BASE/profiles" \
  _use_all_schema:=true \
  _min_switch_interval_s:=3.0 \
  _switch_margin:=0.05 \
  _score_publish_hz:=5.0 \
  >/tmp/profile_mgr_${STEM}.log 2>&1 &
PM_PID=$!
sleep 0.5

rosrun 4WD_description nodes/camera_adaptive_trust_node_vec.py \
  _model:="$OUTDIR/model.joblib" \
  _feature_list_csv:="$OUTDIR/feature_importance.csv" \
  _state:="$STATE_OUT" \
  _out_csv:="$CSV_OUT" \
  _phenomenon:=newbags \
  _level:="eval_${STEM}" \
  _learn_enabled:=false \
  _calib_samples:=300 \
  _alarm_threshold:=0.68 \
  >/tmp/trust_node_${STEM}.log 2>&1 &
TRUST_PID=$!

rostopic echo -p /camera/active_profile > "$AUX_ACTIVE" 2>/dev/null &
ECHO_ACTIVE_PID=$!
rostopic echo -p /camera/profile_switch > "$AUX_SWITCH" 2>/dev/null &
ECHO_SWITCH_PID=$!
rostopic echo -p /camera/curve_top_causes > "$AUX_CAUSES" 2>/dev/null &
ECHO_CAUSES_PID=$!

sleep 1

rosbag play "$BAG_PATH" --clock --quiet

sleep 1

kill "$ECHO_ACTIVE_PID" "$ECHO_SWITCH_PID" "$ECHO_CAUSES_PID" >/dev/null 2>&1 || true
kill "$TRUST_PID" "$PM_PID" >/dev/null 2>&1 || true
kill "$ROSCORE_PID" >/dev/null 2>&1 || true

echo "DONE: $BAG"
echo "CSV:   $CSV_OUT"
echo "STATE: $STATE_OUT"
echo "AUX:   $AUX_ACTIVE"
echo "AUX:   $AUX_SWITCH"
echo "AUX:   $AUX_CAUSES"

echo ""
echo "Tail trust node log:"
tail -n 40 "/tmp/trust_node_${STEM}.log" || true
