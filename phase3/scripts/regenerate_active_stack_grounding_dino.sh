#!/usr/bin/env bash
# Regenerate active paired stack for Grounding DINO proposals + legacy_waterseg context.
# Run from workspace root; requires PYTHONPATH=.
#
# Order:
#   1) (Optional but recommended once) snapshot old YOLO11 manifests + aligned -> baseline_yolo11/
#   2) Promote/copy experiment DINO JSON -> data/branch_outputs/proposal/grounding_dino/
#   3) Rebuild frame + proposal manifests + aligned ProposalContextPair records
#   4) Regenerate Phase 5 proxy reliability labels (v2 artifact name in phase5_reliability_train.yaml)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT"

echo "== 1) Optional: snapshot YOLO11 paired tree (skip if already done) =="
echo "    bash scripts/snapshot_yolo11_paired_tree.sh"

echo "== 2) Promote Grounding DINO proposal JSON (no GPU) =="
python3 paired/pipelines/promote_grounding_dino_proposals.py

echo "== 3) build_paired_manifests (uses configs/paired_stack.yaml) =="
python3 paired/pipelines/build_paired_manifests.py --config configs/paired_stack.yaml

echo "== 4) generate_reliability_labels =="
python3 training/labels/generate_reliability_labels.py --config configs/phase5_reliability_train.yaml

echo "Done. Next: python3 training/train_reliability.py --config configs/phase5_reliability_train.yaml"
