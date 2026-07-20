#!/usr/bin/env python3
"""
Phase 3 runtime CLI: score one aligned ProposalContextPair JSON using packaged defaults.

Loads PackagedReliabilityRuntime once (stderr startup banner). Prints one JSON object
to stdout with probability, thresholded decision, and policy echo fields.

Example:
  cd camera_phase3_restart && PYTHONPATH=. python3 runtime/score_aligned_record_cli.py \\
    --aligned-json data/paired/dino_mask2former/aligned/records/dusk_barge__000000_p000.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from runtime.packaged_reliability_entry import (  # noqa: E402
    default_active_operating_point_path,
    open_packaged_reliability,
    score_aligned_record,
)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Score p(reliable) for one aligned record JSON (packaged operating point by default)."
    )
    ap.add_argument(
        "--aligned-json",
        required=True,
        help="Path to aligned ProposalContextPair JSON (e.g. .../aligned/records/*_p000.json)",
    )
    ap.add_argument(
        "--operating-point",
        default=None,
        help=f"Override operating point JSON (default: {default_active_operating_point_path()})",
    )
    ap.add_argument("--project-root", default=_ROOT, help="camera_phase3_restart root")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    root = os.path.abspath(args.project_root)
    aligned = args.aligned_json if os.path.isabs(args.aligned_json) else os.path.join(
        root, args.aligned_json
    )
    if not os.path.isfile(aligned):
        print(f"Missing aligned JSON: {aligned}", file=sys.stderr)
        return 1

    rt = open_packaged_reliability(
        args.operating_point,
        device=args.device,
        project_root=root,
    )
    out = score_aligned_record(rt, aligned)
    out["checkpoint_selection"] = str(rt._checkpoint_payload.get("selection", ""))
    out["packaged_checkpoint_selection_criterion"] = rt.packaged_checkpoint_selection_criterion
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
