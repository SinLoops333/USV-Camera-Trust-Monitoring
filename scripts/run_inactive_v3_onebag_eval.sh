#!/usr/bin/env bash
# INACTIVE v3 one-bag bag-evaluation dry run.
#
# Runs the existing Phase 3 bag-eval pipeline against a single bag using the
# v3 reliability checkpoint and characterization-only threshold (0.825) via an
# EXPLICIT operating-point JSON (no modification of
# configs/active_reliability_operating_point.json).
#
# This script intentionally diverges from scripts/run_phase3_bag_eval.sh so
# it cannot be confused with the active runtime:
#   - filename contains "inactive_v3";
#   - it REQUIRES --operating-point pointing at an inactive v3 shim JSON
#     (no default; fails fast if missing);
#   - it uses camera_phase3_bag_eval_session_inactive_v3.launch, which is the
#     only launch file that forwards `operating_point` all the way to the
#     reliability node;
#   - it refuses to run if --operating-point points at the active JSON.
#
# This is NOT a runtime script. It is NOT a six-bag benchmark. It is NOT an
# activation step. It does NOT change tau. It does NOT write any active config.
#
# Usage:
#   ./run_inactive_v3_onebag_eval.sh \
#       --out TEST_RUN_DIR \
#       --operating-point /abs/path/to/inactive_v3_operating_point_RUNTIME_SCHEMA.json \
#       --bag /abs/path/to/move_pass_launch.bag \
#       [--rate 0.5] [--duration 60] [--warmup 360]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PH3_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
ACTIVE_OP_ABS="$PH3_ROOT/configs/active_reliability_operating_point.json"

RATE="0.5"
DURATION="60"
WARMUP="360"
OUT=""
OP=""
BAG=""
PAIRED_STACK="configs/paired_stack.yaml"
MAX_RATE_HZ="1.0"   # characterize protocol
PROTOCOL="characterize"
STARTED_ROSCORE=0
KEEP_MASTER=0

usage() {
  echo "usage: $0 --out OUTPUT_DIR --operating-point INACTIVE_V3_OP_JSON --bag BAG_PATH" >&2
  echo "       [--rate 0.5] [--duration 60] [--warmup 360] [--keep-master]" >&2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --out) OUT="$2"; shift 2 ;;
    --operating-point) OP="$2"; shift 2 ;;
    --bag) BAG="$2"; shift 2 ;;
    --rate) RATE="$2"; shift 2 ;;
    --duration) DURATION="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --keep-master) KEEP_MASTER=1; shift ;;
    *) echo "unknown arg: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "$OUT" || -z "$OP" || -z "$BAG" ]]; then
  usage
  exit 1
fi
if [[ ! -f "$OP" ]]; then
  echo "[inactive_v3_onebag] operating point missing: $OP" >&2
  exit 1
fi
OP_ABS="$(cd "$(dirname "$OP")" && pwd)/$(basename "$OP")"
if [[ "$OP_ABS" == "$ACTIVE_OP_ABS" ]]; then
  echo "[inactive_v3_onebag] refusing to run against the ACTIVE operating point $ACTIVE_OP_ABS" >&2
  exit 2
fi
python3 - "$OP_ABS" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    d = json.load(f)
if d.get("active", True) is not False:
    print("[inactive_v3_onebag] refusing: operating point does not declare active=false", file=sys.stderr)
    sys.exit(3)
PY

if [[ ! -f "$BAG" ]]; then
  echo "[inactive_v3_onebag] bag missing: $BAG" >&2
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

RUNTIME_REL="outputs/ros_live_runtime"
case "$OUT" in
  "$PH3_ROOT"/*) RUNTIME_REL="${OUT#"$PH3_ROOT/"}/ros_live_runtime" ;;
esac

ROSCORE_PID=""
if ! rosnode list &>/dev/null; then
  echo "[inactive_v3_onebag] starting roscore..." >&2
  roscore >"$OUT/roscore.log" 2>&1 &
  ROSCORE_PID=$!
  STARTED_ROSCORE=1
  sleep 2
fi

echo "[inactive_v3_onebag] operating_point=$OP_ABS (INACTIVE v3)" >&2
stdbuf -oL roslaunch 4WD_description camera_phase3_bag_eval_session_inactive_v3.launch \
  output_dir:="$OUT" \
  live_bag_id:=inactive_v3_onebag \
  paired_stack_yaml:="$PAIRED_STACK" \
  runtime_subdir:="$RUNTIME_REL" \
  max_rate_hz:="$MAX_RATE_HZ" \
  operating_point:="$OP_ABS" \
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

echo "[inactive_v3_onebag] waiting up to ${WARMUP}s for models (see launch.log)..." >&2
MODELS_OK=0
for _ in $(seq 1 "$WARMUP"); do
  if grep -q "models ready" "$OUT/launch.log" 2>/dev/null; then
    echo "[inactive_v3_onebag] models ready" >&2
    MODELS_OK=1
    break
  fi
  sleep 1
done
if [[ "$MODELS_OK" -ne 1 ]]; then
  echo "[inactive_v3_onebag] warning: 'models ready' not seen yet; continuing (first image triggers HF load)" >&2
fi

BID="$(basename "$BAG" .bag)"
echo "[inactive_v3_onebag] bag=$BID rate=$RATE duration=${DURATION} protocol=$PROTOCOL max_rate_hz=$MAX_RATE_HZ" >&2
rosparam set /phase3_eval/current_bag_id "$BID"
rosbag play "$BAG" -r "$RATE" --topics /center_camera/image_color/compressed --duration="$DURATION" \
  >"$OUT/rosbag_${BID}.log" 2>&1 || true
sleep 2

python3 "$SCRIPT_DIR/summarize_phase3_bag_eval.py" "$EVENTS" \
  --write "$OUT/per_bag_summary.json" \
  --csv "$OUT/events.csv" \
  --characterization-threshold 0.825

echo "[inactive_v3_onebag] done -> $OUT" >&2
