#!/usr/bin/env bash
# Multi-bag Phase 3 eval: roslaunch session + sequential rosbag play + JSONL + summaries.
#
# Eval protocol (producer max_rate_hz passed into camera_phase3_bag_eval_session.launch only;
# live_e2e / bag_e2e launch defaults stay 0.2 Hz unless you override there):
#   --protocol characterize (default) — denser sampling (1.0 Hz) for trustworthy single-bag
#     characterization and focused bag studies (recommended default for this script).
#   --protocol light — sparse sampling (0.2 Hz), matches long-session / historical six-bag bundles.
#   --max-rate-hz X — wins over --protocol when set (custom cap).
#
# Usage:
#   ./run_phase3_bag_eval.sh --out DIR [--rate 0.5] [--duration BAG_SECONDS] [--warmup SEC]
#       [--paired-stack YAML] [--protocol light|characterize] [--max-rate-hz X] [--keep-master]
#       BAG1.bag [BAG2.bag ...]
#
# Requires: sourced workspace (4WD_description on ROS_PACKAGE_PATH), roscore optional (started if needed).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RATE="0.5"
DURATION=""
WARMUP="120"
OUT=""
PAIRED_STACK="configs/paired_stack.yaml"
PROTOCOL="characterize"
EXPLICIT_MAX_RATE_HZ=""
STARTED_ROSCORE=0
KEEP_MASTER=0

usage() {
  echo "usage: $0 --out OUTPUT_DIR [--rate 0.5] [--duration BAG_TIME_SEC] [--warmup SEC]" >&2
  echo "       [--paired-stack YAML] [--protocol light|characterize] [--max-rate-hz X] [--keep-master] BAG..." >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --out) OUT="$2"; shift 2 ;;
    --rate) RATE="$2"; shift 2 ;;
    --duration) DURATION="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --paired-stack) PAIRED_STACK="$2"; shift 2 ;;
    --protocol)
      PROTOCOL="$2"
      if [[ "$PROTOCOL" != "light" && "$PROTOCOL" != "characterize" ]]; then
        echo "$0: --protocol must be light or characterize" >&2
        exit 1
      fi
      shift 2
      ;;
    --max-rate-hz) EXPLICIT_MAX_RATE_HZ="$2"; shift 2 ;;
    --keep-master) KEEP_MASTER=1; shift ;;
    *) break ;;
  esac
done

if [[ -n "$EXPLICIT_MAX_RATE_HZ" ]]; then
  MAX_RATE_HZ="$EXPLICIT_MAX_RATE_HZ"
elif [[ "$PROTOCOL" == "light" ]]; then
  MAX_RATE_HZ="0.2"
else
  MAX_RATE_HZ="1.0"
fi

if [[ -z "$OUT" ]]; then
  usage
  exit 1
fi
if [[ $# -lt 1 ]]; then
  echo "need at least one .bag path" >&2
  exit 1
fi

source /opt/ros/noetic/setup.bash
if [[ -f "${CATKIN_WS:-$HOME/catkin_ws}/devel/setup.bash" ]]; then
  # shellcheck disable=SC1091
  source "${CATKIN_WS:-$HOME/catkin_ws}/devel/setup.bash"
fi

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
EVENTS="$OUT/events.jsonl"
: >"$EVENTS"

PH3_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
# Isolate aligned JSON + masks under each eval output dir (path relative to phase3_project_root).
RUNTIME_REL="outputs/ros_live_runtime"
case "$OUT" in
  "$PH3_ROOT"/*) RUNTIME_REL="${OUT#"$PH3_ROOT/"}/ros_live_runtime" ;;
esac

ROSCORE_PID=""
if ! rosnode list &>/dev/null; then
  echo "[phase3_bag_eval] starting roscore..." >&2
  roscore >"$OUT/roscore.log" 2>&1 &
  ROSCORE_PID=$!
  STARTED_ROSCORE=1
  sleep 2
fi

stdbuf -oL roslaunch 4WD_description camera_phase3_bag_eval_session.launch \
  output_dir:="$OUT" \
  live_bag_id:=bag_eval_session \
  paired_stack_yaml:="$PAIRED_STACK" \
  runtime_subdir:="$RUNTIME_REL" \
  max_rate_hz:="$MAX_RATE_HZ" \
  >"$OUT/launch.log" 2>&1 &
LAUNCH_PID=$!

cleanup() {
  kill "$LAUNCH_PID" 2>/dev/null || true
  wait "$LAUNCH_PID" 2>/dev/null || true
  if [[ "$STARTED_ROSCORE" -eq 1 && "$KEEP_MASTER" -eq 0 ]]; then
    if [[ -n "$ROSCORE_PID" ]]; then
      kill "$ROSCORE_PID" 2>/dev/null || true
    fi
  fi
}
trap cleanup EXIT

echo "[phase3_bag_eval] waiting up to ${WARMUP}s for models (see launch.log)..." >&2
MODELS_OK=0
for _ in $(seq 1 "$WARMUP"); do
  if grep -q "models ready" "$OUT/launch.log" 2>/dev/null; then
    echo "[phase3_bag_eval] models ready" >&2
    MODELS_OK=1
    break
  fi
  sleep 1
done
if [[ "$MODELS_OK" -ne 1 ]]; then
  echo "[phase3_bag_eval] warning: models ready not seen in launch.log; continuing anyway" >&2
fi

for BAG in "$@"; do
  if [[ ! -f "$BAG" ]]; then
    echo "[phase3_bag_eval] missing bag: $BAG" >&2
    exit 1
  fi
  BID="$(basename "$BAG" .bag)"
  echo "[phase3_bag_eval] bag=$BID play rate=$RATE duration=${DURATION:-full} eval_protocol=$PROTOCOL max_rate_hz=$MAX_RATE_HZ" >&2
  rosparam set /phase3_eval/current_bag_id "$BID"
  if [[ -n "$DURATION" ]]; then
    rosbag play "$BAG" -r "$RATE" --topics /center_camera/image_color/compressed --duration="$DURATION" \
      >"$OUT/rosbag_${BID}.log" 2>&1 || true
  else
    rosbag play "$BAG" -r "$RATE" --topics /center_camera/image_color/compressed \
      >"$OUT/rosbag_${BID}.log" 2>&1 || true
  fi
  sleep 2
done

python3 "$SCRIPT_DIR/summarize_phase3_bag_eval.py" "$EVENTS" --write "$OUT/per_bag_summary.json" --csv "$OUT/events.csv"

echo "[phase3_bag_eval] done -> $OUT/events.jsonl $OUT/per_bag_summary.json $OUT/events.csv" >&2
