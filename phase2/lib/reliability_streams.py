#!/usr/bin/env python3
"""
Reliability stream helpers for Phase 1 trust redesign.

Pure functions + YAML loaders. Keeps stream badness aligned with legacy directional logic.
"""
from __future__ import annotations

import math
import os
from typing import Any, Dict, List, Tuple

import numpy as np

from trust_utils import safe_float

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None  # type: ignore


STREAM_IDS = ("segmentation", "detection", "runtime_health")


def load_yaml_mapping(path: str) -> Dict[str, Any]:
    """Load a YAML file into a dict; returns {} if missing or PyYAML unavailable."""
    if not path or not os.path.isfile(path):
        return {}
    if yaml is None:
        return {}
    with open(path, "r") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def default_stream_metric_map() -> Dict[str, List[str]]:
    return {
        "segmentation": [
            "mask_iou_prev",
            "mask_flip_frac",
            "shore_std_ema",
            "water_edge_density",
        ],
        "detection": ["boat_best_conf", "boat_track_iou_prev"],
        "runtime_health": ["frame_dt_ms", "mask_ms", "yolo_ms"],
    }


def stream_config_from_mapping(m: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize trust_phase1.yaml content with safe defaults."""
    out = dict(m) if m else {}
    streams = out.get("streams") or {}
    dfl = default_stream_metric_map()
    if not streams:
        out["streams"] = {
            "segmentation": {"id": "segmentation", "metrics": dfl["segmentation"]},
            "detection": {"id": "detection", "metrics": dfl["detection"]},
            "runtime_health": {"id": "runtime_health", "metrics": dfl["runtime_health"]},
        }
    else:
        merged = {}
        for sid in STREAM_IDS:
            spec = streams.get(sid) or {}
            metrics = list(spec.get("metrics") or dfl[sid])
            merged[sid] = {"id": sid, "metrics": metrics}
        out["streams"] = merged
    out.setdefault("uncertainty", {"mode": "bad_mean_raw", "k": 2.5})
    out.setdefault("confidence", {"mode": "one_minus_linear", "scale": 2.5, "tau": 1.0})
    out.setdefault(
        "stream_curve",
        {
            "use_per_stream_k": False,
            "curve_k_by_stream": {},
            "fusion_weights": {"segmentation": 1.0, "detection": 1.0, "runtime_health": 0.6},
        },
    )
    return out


def load_detection_groups(path: str) -> List[Dict[str, Any]]:
    data = load_yaml_mapping(path)
    groups = data.get("groups")
    if not isinstance(groups, list):
        return []
    return [g for g in groups if isinstance(g, dict)]


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


def metric_valid(metrics: Dict[str, float], k: str) -> bool:
    if k not in metrics:
        return False
    v = safe_float(metrics.get(k, None), default=float("nan"))
    if math.isnan(v) or math.isinf(v):
        return False
    return True


def robust_z(x: float, med: float, iqr: float, iqr_floor: float) -> float:
    denom = max(float(iqr), float(iqr_floor))
    return (float(x) - float(med)) / denom


def bad_deviation(z: float, polarity: int) -> float:
    if polarity > 0:
        return max(0.0, -z)
    if polarity < 0:
        return max(0.0, +z)
    return abs(z)


def weighted_bad_mean_for_keys(
    keys: List[str],
    metrics: Dict[str, float],
    ema_med: Dict[str, float],
    baseline_med: Dict[str, float],
    ema_iqr: Dict[str, float],
    baseline_iqr: Dict[str, float],
    metric_polarity: Dict[str, int],
    metric_weights: Dict[str, float],
    iqr_floor: float,
    weight_sum_floor: float,
    boat_ok: bool,
) -> Tuple[float, List[Tuple[str, float]]]:
    """Mirror AdaptiveTrustEngine per-metric badness for a subset of keys."""
    weighted_bads: List[float] = []
    active_weights: List[float] = []
    contrib: List[Tuple[str, float]] = []

    for k in keys:
        if k.startswith("boat_") and (not boat_ok):
            continue
        if not metric_valid(metrics, k):
            continue

        med = float(ema_med.get(k, baseline_med.get(k, 0.0)))
        iqr = float(ema_iqr.get(k, baseline_iqr.get(k, iqr_floor)))
        z = robust_z(float(metrics[k]), med, iqr, iqr_floor)
        pol = int(metric_polarity.get(k, 0))
        b = bad_deviation(z, pol)
        w = float(metric_weights.get(k, 1.0))
        weighted_bads.append(w * b)
        active_weights.append(w)
        contrib.append((k, w * b))

    if weighted_bads:
        weight_sum = max(float(np.sum(active_weights)), weight_sum_floor)
        bad_mean = float(np.sum(weighted_bads) / weight_sum)
    else:
        bad_mean = 0.0
    contrib.sort(key=lambda t: t[1], reverse=True)
    return bad_mean, contrib


def uncertainty_from_bad_mean(bad_mean: float, cfg: Dict[str, Any]) -> float:
    ucfg = cfg.get("uncertainty") or {}
    mode = str(ucfg.get("mode", "bad_mean_raw"))
    k = float(ucfg.get("k", 2.5) or 2.5)
    if mode == "one_minus_exp":
        return float(1.0 - math.exp(-max(0.0, bad_mean) / max(k, 1e-6)))
    return float(max(0.0, bad_mean))


def confidence_from_uncertainty(u: float, cfg: Dict[str, Any]) -> float:
    ccfg = cfg.get("confidence") or {}
    mode = str(ccfg.get("mode", "one_minus_linear"))
    scale = float(ccfg.get("scale", 2.5) or 2.5)
    tau = float(ccfg.get("tau", 1.0) or 1.0)
    u = max(0.0, float(u))
    if mode == "exp_tau":
        return clamp(math.exp(-u / max(tau, 1e-6)), 0.0, 1.0)
    return clamp(1.0 - u / max(scale, 1e-6), 0.0, 1.0)


def trust_curve_from_bad_mean(bad_mean: float, curve_k: float) -> float:
    return float(math.exp(-max(0.0, float(bad_mean)) / max(float(curve_k), 1e-6)))


def per_stream_badness(
    stream_metrics: Dict[str, List[str]],
    metrics: Dict[str, float],
    ema_med: Dict[str, float],
    baseline_med: Dict[str, float],
    ema_iqr: Dict[str, float],
    baseline_iqr: Dict[str, float],
    metric_polarity: Dict[str, int],
    metric_weights: Dict[str, float],
    iqr_floor: float,
    weight_sum_floor: float,
    boat_ok: bool,
) -> Dict[str, Tuple[float, List[Tuple[str, float]]]]:
    out: Dict[str, Tuple[float, List[Tuple[str, float]]]] = {}
    for sid, keys in stream_metrics.items():
        out[sid] = weighted_bad_mean_for_keys(
            keys,
            metrics,
            ema_med,
            baseline_med,
            ema_iqr,
            baseline_iqr,
            metric_polarity,
            metric_weights,
            iqr_floor,
            weight_sum_floor,
            boat_ok,
        )
    return out


def fuse_stream_curves(
    trust_curve_by_stream: Dict[str, float],
    conf_by_stream: Dict[str, float],
    fusion_weights: Dict[str, float],
) -> float:
    """Weighted blend: sum w*c*tc / sum w*c (fallback1.0 if denom ~0)."""
    num = 0.0
    den = 0.0
    for sid, tc in trust_curve_by_stream.items():
        w = float(fusion_weights.get(sid, 1.0))
        c = float(conf_by_stream.get(sid, 1.0))
        num += w * c * float(tc)
        den += w * c
    if den <= 1e-12:
        return 1.0
    return clamp(num / den, 0.0, 1.0)


def dominant_stream(uncertainty_by_stream: Dict[str, float]) -> str:
    best = ""
    best_u = -1.0
    for sid, u in uncertainty_by_stream.items():
        if float(u) > best_u:
            best_u = float(u)
            best = sid
    return best


def detection_group_for_det(
    det_cls: int,
    det_name: str,
    groups: List[Dict[str, Any]],
) -> Tuple[str, float]:
    """Return (group_id, priority_weight) for one detection."""
    name_l = (det_name or "").lower()
    for g in groups:
        if str(g.get("id", "")) == "general":
            continue
        ids = g.get("coco_class_ids") or []
        try:
            idset = {int(x) for x in ids}
        except (TypeError, ValueError):
            idset = set()
        if det_cls in idset:
            return str(g.get("id", "unknown")), float(g.get("priority_weight", 0.0))

    best_id = "general"
    best_pri = -1.0
    gen_pri = 0.15
    for g in groups:
        gid = str(g.get("id", ""))
        pri = float(g.get("priority_weight", 0.0))
        if gid == "general":
            gen_pri = pri
            continue
        matched = False
        for kw in g.get("name_keywords") or []:
            if kw and str(kw).lower() in name_l:
                matched = True
                break
        if matched and pri > best_pri:
            best_pri = pri
            best_id = gid
    if best_id == "general":
        return "general", gen_pri
    return best_id, best_pri


def summarize_detections(
    dets: List[Dict[str, Any]],
    groups: List[Dict[str, Any]],
) -> Tuple[float, float, float, Dict[str, int]]:
    """
    Returns:
      det_marine_weighted_score: sum(conf * priority_weight) per det
      det_top_priority_weight: max priority among groups with >=1 det
      det_priority_bitmask: bits by group index in *groups* list (general excluded from bits)
      counts_by_group
    """
    counts: Dict[str, int] = {}
    for g in groups:
        gid = str(g.get("id", ""))
        if gid:
            counts[gid] = 0

    weighted = 0.0
    for d in dets:
        cid = int(d.get("cls", -1))
        name = str(d.get("name", ""))
        conf = float(d.get("conf", 0.0))
        gid, pri = detection_group_for_det(cid, name, groups)
        counts[gid] = counts.get(gid, 0) + 1
        weighted += conf * pri

    top_pri = 0.0
    bitmask = 0
    for i, g in enumerate(groups):
        gid = str(g.get("id", ""))
        pri = float(g.get("priority_weight", 0.0))
        if gid == "general":
            continue
        if counts.get(gid, 0) > 0:
            bitmask |= 1 << i
            if pri > top_pri:
                top_pri = pri

    return float(weighted), float(top_pri), float(bitmask), counts
