"""Runtime-facing entry points for Phase 3 reliability (ROS / online hooks use this package)."""

from .packaged_reliability_entry import (
    open_packaged_reliability,
    score_aligned_record,
    score_aligned_record_paths,
)

__all__ = ["open_packaged_reliability", "score_aligned_record", "score_aligned_record_paths"]
