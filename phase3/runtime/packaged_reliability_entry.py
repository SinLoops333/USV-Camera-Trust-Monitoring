"""
Default online / ROS-facing construction path for packaged Phase 3 reliability.

Uses PackagedReliabilityRuntime only (PR-AUC checkpoint + calibrated threshold from
configs/active_reliability_operating_point.json). Instantiating the runtime prints the
startup banner to stderr once per instance.

Run with project root on PYTHONPATH, e.g. from camera_phase3_restart:
  PYTHONPATH=. python3 -c "from runtime.packaged_reliability_entry import open_packaged_reliability; open_packaged_reliability()"
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from training.reliability_operating_point import PackagedReliabilityRuntime, default_active_operating_point_path  # noqa: E402


def open_packaged_reliability(
    operating_point_path: Optional[str] = None,
    *,
    device: str = "cpu",
    project_root: Optional[str] = None,
) -> PackagedReliabilityRuntime:
    """
    Single call site for future ROS nodes: same defaults as batch scoring CLIs.

    Overrides remain explicit via arguments; there is no silent fallback to min-BCE or t=0.5.
    """
    root = os.path.abspath(project_root) if project_root else _ROOT
    return PackagedReliabilityRuntime(
        operating_point_path=operating_point_path,
        device=device,
        project_root=root,
    )


def score_aligned_record(
    rt: PackagedReliabilityRuntime,
    aligned_json_path: str,
) -> Dict[str, Any]:
    """
    One-shot scoring for a single aligned ProposalContextPair JSON (same format as
    predict_aligned_json_file). Use after open_packaged_reliability() in a long-lived node.
    """
    prob, reliable = rt.predict_aligned_json_file(aligned_json_path)
    return {
        "aligned_json": os.path.abspath(aligned_json_path),
        "prob_reliable": prob,
        "reliable": bool(reliable),
        "decision_threshold": rt.threshold,
        "threshold_criterion": rt.threshold_criterion,
        "operating_point": rt.operating_point_path,
        "checkpoint": rt.checkpoint_path,
        "run_id": rt.run_id,
    }


def score_aligned_record_paths(
    aligned_json_path: str,
    *,
    operating_point_path: Optional[str] = None,
    device: str = "cpu",
    project_root: Optional[str] = None,
) -> Tuple[Dict[str, Any], PackagedReliabilityRuntime]:
    """Convenience: load packaged runtime + score one file (loads weights each call)."""
    rt = open_packaged_reliability(
        operating_point_path, device=device, project_root=project_root
    )
    return score_aligned_record(rt, aligned_json_path), rt


__all__ = [
    "open_packaged_reliability",
    "PackagedReliabilityRuntime",
    "default_active_operating_point_path",
    "score_aligned_record",
    "score_aligned_record_paths",
]
