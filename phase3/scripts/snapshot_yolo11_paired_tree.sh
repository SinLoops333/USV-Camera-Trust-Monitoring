#!/usr/bin/env bash
# One-time (or rare) snapshot of the YOLO11-era paired tree before switching active manifests
# to Grounding DINO. Preserves manifests + aligned records under data/paired/baseline_yolo11/.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
DEST="$ROOT/data/paired/baseline_yolo11"
mkdir -p "$DEST/aligned"
if [[ -f "$DEST/frame_paired_manifest.jsonl" ]]; then
  echo "Refusing to overwrite existing $DEST/frame_paired_manifest.jsonl — remove it first if you really want to refresh."
  exit 1
fi
cp -a "$ROOT/data/paired/frame_paired_manifest.jsonl" "$DEST/"
cp -a "$ROOT/data/paired/proposal_paired_manifest.jsonl" "$DEST/"
# Aligned records (large): copy tree
if [[ -d "$ROOT/data/paired/aligned" ]]; then
  rsync -a "$ROOT/data/paired/aligned/" "$DEST/aligned/"
fi
echo "Snapshot YOLO11 paired artifacts -> $DEST"
