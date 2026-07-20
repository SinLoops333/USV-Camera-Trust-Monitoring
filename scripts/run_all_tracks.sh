#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -f /opt/ros/noetic/setup.bash ]]; then
  # shellcheck source=/dev/null
  source /opt/ros/noetic/setup.bash
fi

LOGDIR="$ROOT/logs"
mkdir -p "$LOGDIR"
TS="$(date +%Y%m%d_%H%M%S)"
COMBINED="$LOGDIR/run_all_${TS}.log"

run_one () {
  local name="$1"
  shift
  echo "===== $name =====" | tee -a "$COMBINED"
  if "$@" 2>&1 | tee -a "$COMBINED"; then
    echo "[ok] $name" | tee -a "$COMBINED"
  else
    echo "[fail] $name (continuing)" | tee -a "$COMBINED"
  fi
}

run_one "legacy_waterseg" python3 "$ROOT/models/legacy_waterseg/infer.py" --config "$ROOT/configs/benchmark.yaml"
run_one "yolo11" python3 "$ROOT/models/yolo11/infer.py" --config "$ROOT/configs/benchmark.yaml"
run_one "yolo26" python3 "$ROOT/models/yolo26/infer.py" --config "$ROOT/configs/benchmark.yaml"
run_one "segformer" python3 "$ROOT/models/segformer/infer.py" --config "$ROOT/configs/benchmark.yaml"
run_one "mask2former" python3 "$ROOT/models/mask2former/infer.py" --config "$ROOT/configs/benchmark.yaml"

echo "Log: $COMBINED"
