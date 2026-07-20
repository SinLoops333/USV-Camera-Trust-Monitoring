#!/usr/bin/env bash
# One command: full benchmark evidence bundle under camera_phase3_restart/test/run_NNN/.
#
# Usage:
#   ./run_phase3_benchmark_bundle.sh [--rate 0.5] [--duration BAG_SEC] [--warmup 180] [--paired-stack YAML]
#       [--keep-master] [--run-dir PATH] BAG1.bag [BAG2.bag ...]
#
# With no --run-dir, allocates test/run_001, test/run_002, ... (first free).
#
# Uses sparse producer sampling (--protocol light, 0.2 Hz) for multi-bag bundles so runs stay
# comparable to historical evidence bundles. For single-bag characterization use
# run_phase3_bag_eval.sh defaults (characterize / 1.0 Hz) instead.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PHASE3_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUNDLES_ROOT="$PHASE3_ROOT/test"

RATE="0.5"
DURATION=""
WARMUP="180"
PAIRED_STACK="configs/paired_stack.yaml"
KEEP_MASTER=0
RUN_DIR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rate) RATE="$2"; shift 2 ;;
    --duration) DURATION="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --paired-stack) PAIRED_STACK="$2"; shift 2 ;;
    --keep-master) KEEP_MASTER=1; shift ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    *) break ;;
  esac
done

if [[ $# -lt 1 ]]; then
  echo "usage: $0 [--rate 0.5] [--duration SEC] [--warmup SEC] [--paired-stack YAML] [--keep-master] [--run-dir DIR] BAG1.bag [BAG2...]" >&2
  exit 1
fi

mkdir -p "$BUNDLES_ROOT"
if [[ -z "$RUN_DIR" ]]; then
  n=1
  while [[ -d "$BUNDLES_ROOT/run_$(printf '%03d' "$n")" ]]; do
    n=$((n + 1))
  done
  RUN_DIR="$BUNDLES_ROOT/run_$(printf '%03d' "$n")"
fi

mkdir -p "$RUN_DIR/raw" "$RUN_DIR/config_snapshot" "$RUN_DIR/summaries" "$RUN_DIR/plots" \
  "$RUN_DIR/overlays" "$RUN_DIR/aligned_samples" "$RUN_DIR/env"

{
  date -Is 2>/dev/null || date
  echo "command: $0 $*"
  echo "phase3_root: $PHASE3_ROOT"
  echo "run_dir: $RUN_DIR"
} >"$RUN_DIR/command_log.txt"

cp -a "$PHASE3_ROOT/configs/active_reliability_operating_point.json" "$RUN_DIR/config_snapshot/" 2>/dev/null || true
cp -a "$PHASE3_ROOT/configs/paired_stack.yaml" "$RUN_DIR/config_snapshot/" 2>/dev/null || true
cp -a "$PHASE3_ROOT/configs/phase5_reliability_train.yaml" "$RUN_DIR/config_snapshot/" 2>/dev/null || true

BAG_JSON=$(mktemp)
trap 'rm -f "$BAG_JSON"' EXIT
python3 -c "import json,os,sys; bags=[{'bag_id':os.path.splitext(os.path.basename(p))[0],'path':os.path.abspath(p)} for p in sys.argv[2:]]; json.dump(bags,open(sys.argv[1],'w'),indent=2)" "$BAG_JSON" "$@"

DUR_ARG="${DURATION:-__NONE__}"
python3 - "$PHASE3_ROOT" "$RUN_DIR" "$RATE" "$WARMUP" "$DUR_ARG" "$BAG_JSON" "$PAIRED_STACK" "light" <<'PY'
import json, sys, datetime
from pathlib import Path

phase3 = Path(sys.argv[1]).resolve()
run_dir = Path(sys.argv[2]).resolve()
rate = float(sys.argv[3])
warmup = float(sys.argv[4])
dur_raw = sys.argv[5].strip()
duration = None if dur_raw == "__NONE__" else float(dur_raw)
bags = json.loads(Path(sys.argv[6]).read_text(encoding="utf-8"))
paired_relpath = sys.argv[7].strip()
eval_protocol = sys.argv[8].strip()

op_path = phase3 / "configs" / "active_reliability_operating_point.json"
op = json.loads(op_path.read_text())
policy = op.get("active_operating_policy") or {}

manifest = {
    "schema_version": "phase3_evidence_bundle_v1",
    "created_utc": datetime.datetime.utcnow().replace(microsecond=0).isoformat() + "Z",
    "phase3_project_root": str(phase3),
    "run_directory": str(run_dir),
    "replay_rate": rate,
    "bag_play_duration_bag_timeline_sec": duration,
    "warmup_sec": warmup,
    "eval_protocol": eval_protocol,
    "max_rate_hz": 0.2,
    "proposal_policy": "best",
    "image_topic": "/center_camera/image_color/compressed",
    "bags": bags,
    "operating_point": {
        "config_path": str(op_path),
        "run_id": op.get("run_id"),
        "decision_threshold": policy.get("decision_threshold"),
        "threshold_criterion": policy.get("default_threshold_criterion"),
        "checkpoint_path_relative": op.get("checkpoint_path_relative"),
    },
    "paired_stack_config_relative": paired_relpath,
}
(run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

export CATKIN_WS="${CATKIN_WS:-$HOME/catkin_ws}"
EXTRA=()
[[ -n "$DURATION" ]] && EXTRA+=(--duration "$DURATION")
[[ "$KEEP_MASTER" -eq 1 ]] && EXTRA+=(--keep-master)

"$SCRIPT_DIR/run_phase3_bag_eval.sh" --out "$RUN_DIR/raw" --rate "$RATE" \
  --warmup "$WARMUP" --paired-stack "$PAIRED_STACK" --protocol light "${EXTRA[@]}" "$@"

python3 "$SCRIPT_DIR/package_phase3_evidence_bundle.py" "$RUN_DIR"

echo "[benchmark_bundle] complete -> $RUN_DIR" >&2
