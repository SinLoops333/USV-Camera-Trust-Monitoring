#!/usr/bin/env python3
"""
Copy existing per-frame Grounding DINO ProposalBranchOutput JSON into the canonical
`data/branch_outputs/proposal/grounding_dino/` tree (no GPU).

Source defaults to the detector-coverage experiment output; rewrites:
  branch_impl -> "grounding_dino"
  drops experiment-only branch_meta keys if present.

Use when experiment JSON already covers all benchmark frames and matches current prompts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src-dir",
        default=os.path.join(
            _ROOT,
            "experiments/detector_coverage_diagnostic/outputs/proposals_grounding_dino_supplement",
        ),
    )
    ap.add_argument(
        "--dst-dir",
        default=os.path.join(_ROOT, "data/branch_outputs/proposal/grounding_dino"),
    )
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    src = args.src_dir
    dst = args.dst_dir
    if not os.path.isdir(src):
        print(f"Missing source dir: {src}", file=sys.stderr)
        return 1

    if not args.dry_run:
        os.makedirs(dst, exist_ok=True)

    n = 0
    for name in sorted(os.listdir(src)):
        if not name.endswith(".json"):
            continue
        sp = os.path.join(src, name)
        dp = os.path.join(dst, name)
        with open(sp, "r", encoding="utf-8") as f:
            doc = json.load(f)
        doc["branch_impl"] = "grounding_dino"
        bm = doc.get("branch_meta") or {}
        bm.pop("experiment", None)
        doc["branch_meta"] = bm
        if args.dry_run:
            n += 1
            continue
        with open(dp, "w", encoding="utf-8") as out:
            json.dump(doc, out, indent=2)
        n += 1

    action = "Would copy" if args.dry_run else "Wrote"
    print(f"{action} {n} files -> {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
