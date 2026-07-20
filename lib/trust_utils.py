#!/usr/bin/env python3
"""
Shared utility functions for the camera trust-monitoring pipeline.

Consolidated from multiple files to eliminate duplication:
  - safe_float:   robust float conversion
  - parse_schema: comma-separated schema string parser
  - boat_present: boat-detection validity check
  - fit_score:    profile fit score (1/(1 + mean_abs_z))
  - median_iqr:   robust median and IQR
"""
import math
from typing import Any, Dict, List, Tuple

import numpy as np


def safe_float(x: Any, default: float = 0.0) -> float:
    """Convert *x* to float, returning *default* on failure, NaN, or Inf."""
    try:
        if x is None:
            return float(default)
        if isinstance(x, (float, int)):
            v = float(x)
            if math.isnan(v) or math.isinf(v):
                return float(default)
            return v
        return float(x)
    except Exception:
        return float(default)


def parse_schema(s: str) -> List[str]:
    """Parse a comma-separated schema string into a list of field names."""
    s = (s or "").strip()
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def boat_present(
    metrics: Dict[str, float],
    det_min: float = 0.0,
    conf_min: float = 0.05,
    iou_min: float = 0.01,
) -> bool:
    """Return True if *metrics* indicate a valid boat detection."""
    det_boat = safe_float(metrics.get("det_boat", 0.0), 0.0)
    boat_best_conf = safe_float(metrics.get("boat_best_conf", 0.0), 0.0)
    boat_track_iou = safe_float(metrics.get("boat_track_iou_prev", 0.0), 0.0)
    if det_boat <= det_min:
        return False
    if boat_best_conf < conf_min:
        return False
    if boat_track_iou <= iou_min:
        return False
    return True


def fit_score(
    schema_fields: List[str],
    metrics: Dict[str, float],
    prof: dict,
    use_all_schema: bool,
    eps: float = 1e-6,
) -> float:
    """
    Profile fit score in [0, 1].  Higher = metrics look more like this profile.

    Uses robust z = (x - med) / max(iqr, eps).  Score = 1 / (1 + mean_abs_z).
    """
    med = prof.get("baseline_med", {}) or {}
    iqr = prof.get("baseline_iqr", {}) or {}
    if not med or not iqr:
        return 0.0

    if use_all_schema:
        keys = [k for k in schema_fields if (k in med and k in iqr)]
    else:
        keys = sorted(set(med.keys()) & set(iqr.keys()))

    if not keys:
        return 0.0

    acc = 0.0
    n = 0
    for k in keys:
        if k not in metrics:
            continue
        m = safe_float(med.get(k, 0.0))
        s = max(safe_float(iqr.get(k, 0.0)), eps)
        z = (metrics[k] - m) / s
        acc += abs(z)
        n += 1

    if n == 0:
        return 0.0

    mean_abs_z = acc / float(n)
    score = 1.0 / (1.0 + mean_abs_z)
    return max(0.0, min(1.0, score))


def median_iqr(arr, iqr_floor: float = 1e-6) -> Tuple[float, float]:
    """Compute median and IQR (clamped to *iqr_floor*) from an array-like."""
    a = np.asarray(arr, dtype=np.float64)
    med = float(np.median(a))
    q1 = float(np.percentile(a, 25))
    q3 = float(np.percentile(a, 75))
    iqr = float(max(q3 - q1, iqr_floor))
    return med, iqr
