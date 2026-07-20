#!/usr/bin/env bash
# Exports proposal + context via configs/paired_stack.yaml (default: Grounding DINO + legacy_waterseg), then builds manifests.
# For a fast DINO path without re-inference, see scripts/regenerate_active_stack_grounding_dino.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"
python3 paired/pipelines/export_branch_outputs.py "$@"
python3 paired/pipelines/build_paired_manifests.py
