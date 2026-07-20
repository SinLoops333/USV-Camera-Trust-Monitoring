#!/usr/bin/env python3
"""
Phase 5 training entry point.

Default task: PRIMARY reliability classification (proxy labels + MC dropout).
Use --task iou_baseline for the auxiliary heteroscedastic IoU regression path.

Example:
  PYTHONPATH=. python3 training/train.py --config configs/phase5_reliability_train.yaml
  PYTHONPATH=. python3 training/train.py --task iou_baseline --config configs/phase5_iou_baseline.yaml
"""

from __future__ import annotations

import argparse
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--task",
        choices=("reliability", "iou_baseline"),
        default="reliability",
        help="reliability = primary Phase 5; iou_baseline = auxiliary pretext",
    )
    args, rest = ap.parse_known_args()
    sys.argv = [sys.argv[0]] + rest

    if args.task == "reliability":
        from training.train_reliability import main as run

        return run()

    from training.train_iou_baseline import main as run

    return run()


if __name__ == "__main__":
    raise SystemExit(main())
