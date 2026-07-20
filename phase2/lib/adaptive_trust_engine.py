#!/usr/bin/env python3
import csv
import json
import math
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import joblib

from trust_utils import safe_float, boat_present

from reliability_streams import (
    confidence_from_uncertainty,
    dominant_stream,
    fuse_stream_curves,
    load_yaml_mapping,
    per_stream_badness,
    stream_config_from_mapping,
    trust_curve_from_bad_mean,
    uncertainty_from_bad_mean,
)


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return float(max(lo, min(hi, x)))


_safe_float = safe_float


def _unwrap_model_joblib(model_path: str):
    obj = joblib.load(model_path)
    if isinstance(obj, dict) and "model" in obj:
        model = obj["model"]
        feature_names = obj.get("feature_names", None)
        return model, feature_names
    return obj, None


def _load_feature_names_from_feature_importance_csv(path: str) -> List[str]:
    # Expect a column named "feature" or first column as feature name.
    feats = []
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return feats
        if "feature" in reader.fieldnames:
            for row in reader:
                feats.append(row["feature"])
        else:
            first = reader.fieldnames[0]
            for row in reader:
                feats.append(row[first])
    feats = [x.strip() for x in feats if x and x.strip()]
    return feats


@dataclass
class EngineState:
    baseline_med: Dict[str, float]
    baseline_iqr: Dict[str, float]
    ema_med: Dict[str, float]
    ema_iqr: Dict[str, float]
    resid_window: List[float]
    schema_fields: List[str]

    # Calibration support
    calib_buffer: Dict[str, List[float]]
    calib_count: int
    calib_done: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "EngineState":
        return EngineState(
            baseline_med=d.get("baseline_med", {}),
            baseline_iqr=d.get("baseline_iqr", {}),
            ema_med=d.get("ema_med", {}),
            ema_iqr=d.get("ema_iqr", {}),
            resid_window=d.get("resid_window", []),
            schema_fields=d.get("schema_fields", []),
            calib_buffer=d.get("calib_buffer", {}),
            calib_count=int(d.get("calib_count", 0)),
            calib_done=bool(d.get("calib_done", False)),
        )


class AdaptiveTrustEngine:
    """
    Trust parts:
      - trust_curve: robust baseline deviation (directional)
      - trust_ml: model predicted quality in [0,1]
      - trust_conf: stability of model output (MAD-based)
    """

    def __init__(
        self,
        model_path: str,
        state_path: Optional[str] = None,
        init_state_path: Optional[str] = None,
        feature_list_csv: Optional[str] = None,
        trust_metrics: Optional[List[str]] = None,
        metric_polarity: Optional[Dict[str, int]] = None,
        metric_weights: Optional[Dict[str, float]] = None,
        beta: float = 0.30,
        curve_k: float = 2.50,
        iqr_floor: float = 0.02,
        weight_sum_floor: float = 1e-6,
        ema_alpha: float = 0.02,
        resid_window_size: int = 200,
        calib_samples: int = 300,
        learn_enabled: bool = False,
        learn_curve_min: float = 0.70,
        learn_conf_min: float = 0.70,
        learn_missing_max: float = 0.05,
        learn_alarm_block: bool = True,
        alarm_threshold: float = 0.0,
        boat_det_min: float = 0.0,
        boat_conf_min: float = 0.05,
        track_iou_min: float = 0.01,
        conf_mad_scale: float = 0.10,
        conf_fusion_enabled: bool = True,
        stream_trust_enabled: bool = False,
        stream_phase1_yaml: Optional[str] = None,
    ):
        self.model_path = model_path
        self.model, self.model_feature_names = _unwrap_model_joblib(model_path)
        self.model_n_features = int(getattr(self.model, "n_features_in_", 0) or 0)

        self.feature_names = None
        if self.model_feature_names is not None:
            self.feature_names = list(self.model_feature_names)

        if self.feature_names is None:
            auto_csv = None
            if feature_list_csv:
                auto_csv = feature_list_csv
            else:
                out_dir = os.path.dirname(os.path.abspath(model_path))
                cand = os.path.join(out_dir, "feature_importance.csv")
                if os.path.exists(cand):
                    auto_csv = cand
            if auto_csv:
                self.feature_names = _load_feature_names_from_feature_importance_csv(auto_csv)

        if self.feature_names is None:
            raise RuntimeError(
                "Model feature_names not found in joblib and no feature_importance.csv provided/found."
            )

        if self.model_n_features and len(self.feature_names) != self.model_n_features:
            raise RuntimeError(
                "Feature list length mismatch vs model: feature_names={} expected={}.".format(
                    len(self.feature_names), self.model_n_features
                )
            )

        self.state_path = state_path

        self.beta = float(beta)
        self.curve_k = float(curve_k)
        self.iqr_floor = float(iqr_floor)
        self.weight_sum_floor = float(max(weight_sum_floor, 1e-12))
        self.ema_alpha = float(ema_alpha)
        self.resid_window_size = int(resid_window_size)
        self.calib_samples = int(calib_samples)

        self.learn_enabled = bool(learn_enabled)
        self.learn_curve_min = float(learn_curve_min)
        self.learn_conf_min = float(learn_conf_min)
        self.learn_missing_max = float(learn_missing_max)
        self.learn_alarm_block = bool(learn_alarm_block)
        self.alarm_threshold = float(alarm_threshold)

        self.boat_det_min = float(boat_det_min)
        self.boat_conf_min = float(boat_conf_min)
        self.track_iou_min = float(track_iou_min)

        self.conf_mad_scale = float(max(conf_mad_scale, 1e-6))
        self.conf_fusion_enabled = bool(conf_fusion_enabled)

        self.trust_metrics = trust_metrics or [
            "mask_iou_prev",
            "mask_flip_frac",
            "shore_std_ema",
            "water_edge_density",
            "boat_best_conf",
            "boat_track_iou_prev",
        ]

        default_polarity = {
            "mask_iou_prev": +1,
            "boat_best_conf": +1,
            "boat_track_iou_prev": +1,
            "water_edge_density": 0,
            "mask_flip_frac": -1,
            "shore_std_ema": -1,
        }
        self.metric_polarity = dict(default_polarity)
        if metric_polarity:
            for k, v in metric_polarity.items():
                self.metric_polarity[k] = int(v)

        self.metric_weights = {}
        if metric_weights:
            for k, w in metric_weights.items():
                self.metric_weights[k] = float(w)

        self.stream_trust_enabled = bool(stream_trust_enabled)
        self.stream_phase1_yaml = (stream_phase1_yaml or "").strip()
        raw_stream = load_yaml_mapping(self.stream_phase1_yaml) if self.stream_phase1_yaml else {}
        self.stream_cfg = stream_config_from_mapping(raw_stream)
        streams = self.stream_cfg.get("streams", {})
        self.stream_metric_map: Dict[str, List[str]] = {}
        for sid in ("segmentation", "detection", "runtime_health"):
            spec = streams.get(sid) or {}
            self.stream_metric_map[sid] = list(spec.get("metrics", []))
        self.runtime_health_metrics: List[str] = []
        if self.stream_trust_enabled:
            self.runtime_health_metrics = list(self.stream_metric_map.get("runtime_health", []))
        for k in self.runtime_health_metrics:
            self.metric_polarity.setdefault(k, -1)

        self.state: EngineState = EngineState(
            baseline_med={},
            baseline_iqr={},
            ema_med={},
            ema_iqr={},
            resid_window=[],
            schema_fields=[],
            calib_buffer={},
            calib_count=0,
            calib_done=False,
        )

        if init_state_path and os.path.exists(init_state_path):
            self._load_state(init_state_path)
        elif self.state_path and os.path.exists(self.state_path):
            self._load_state(self.state_path)

        for k in self.trust_metrics:
            self.state.calib_buffer.setdefault(k, [])
        for k in self.runtime_health_metrics:
            self.state.calib_buffer.setdefault(k, [])

    # ----------------------------
    # Public wrappers
    # ----------------------------
    def load_state(self, path: str):
        self._load_state(path)

    def set_schema_fields(self, fields: List[str]):
        if fields is None:
            fields = []
        self.state.schema_fields = list(fields)

    def set_alarm_threshold(self, threshold: float):
        """Update the alarm threshold used for adaptation gating."""
        self.alarm_threshold = float(threshold)

    # ----------------------------
    # Internal state IO
    # ----------------------------
    def _load_state(self, path: str):
        with open(path, "r") as f:
            d = json.load(f)
        self.state = EngineState.from_dict(d)

        if self.state.calib_buffer is None:
            self.state.calib_buffer = {}
        for k in self.trust_metrics:
            self.state.calib_buffer.setdefault(k, [])
        for k in self.runtime_health_metrics:
            self.state.calib_buffer.setdefault(k, [])

    def save_state(self, path: Optional[str] = None):
        p = path or self.state_path
        if not p:
            return
        out = self.state.to_dict()
        os.makedirs(os.path.dirname(os.path.abspath(p)), exist_ok=True)
        with open(p, "w") as f:
            json.dump(out, f, indent=2, sort_keys=True)

    # ----------------------------
    # Helpers
    # ----------------------------
    def _metric_valid(self, metrics: Dict[str, float], k: str) -> bool:
        if k not in metrics:
            return False
        v = _safe_float(metrics.get(k, None), default=float("nan"))
        if math.isnan(v) or math.isinf(v):
            return False
        return True

    def _boat_present(self, metrics: Dict[str, float]) -> bool:
        return boat_present(
            metrics,
            det_min=self.boat_det_min,
            conf_min=self.boat_conf_min,
            iou_min=self.track_iou_min,
        )

    def _robust_z(self, x: float, med: float, iqr: float) -> float:
        denom = max(float(iqr), self.iqr_floor)
        return (float(x) - float(med)) / denom

    def _bad_deviation(self, z: float, polarity: int) -> float:
        if polarity > 0:
            return max(0.0, -z)
        if polarity < 0:
            return max(0.0, +z)
        return abs(z)

    def _curve_score_from_baddev(self, baddev: float) -> float:
        return float(math.exp(-float(baddev) / float(self.curve_k)))

    def _all_calib_keys(self) -> List[str]:
        keys = list(self.trust_metrics)
        for k in self.runtime_health_metrics:
            if k not in keys:
                keys.append(k)
        return keys

    def _build_xvec_and_missing_frac(self, metrics: Dict[str, float]) -> Tuple[np.ndarray, float]:
        x = np.zeros((len(self.feature_names),), dtype=np.float32)
        missing = 0
        for i, fn in enumerate(self.feature_names):
            if fn in metrics and self._metric_valid(metrics, fn):
                x[i] = float(metrics[fn])
            else:
                missing += 1
                x[i] = 0.0
        missing_frac = float(missing) / float(len(self.feature_names)) if self.feature_names else 1.0
        return x, missing_frac

    def _update_residual_window(self, resid: float):
        self.state.resid_window.append(float(resid))
        if len(self.state.resid_window) > self.resid_window_size:
            self.state.resid_window = self.state.resid_window[-self.resid_window_size :]

    def _calibration_step(self, metrics: Dict[str, float]):
        boat_ok = self._boat_present(metrics)

        for k in self._all_calib_keys():
            if k.startswith("boat_") and (not boat_ok):
                continue
            if not self._metric_valid(metrics, k):
                continue
            self.state.calib_buffer.setdefault(k, [])
            self.state.calib_buffer[k].append(float(metrics[k]))

        self.state.calib_count = int(self.state.calib_count) + 1

        if self.state.calib_count >= self.calib_samples:
            for k in self._all_calib_keys():
                buf = self.state.calib_buffer.get(k, [])
                if not buf:
                    continue
                arr = np.asarray(buf, dtype=np.float32)
                med = float(np.median(arr))
                q1 = float(np.percentile(arr, 25))
                q3 = float(np.percentile(arr, 75))
                iqr = float(max(q3 - q1, self.iqr_floor))
                self.state.baseline_med[k] = float(med)
                self.state.baseline_iqr[k] = float(iqr)
                self.state.ema_med[k] = float(med)
                self.state.ema_iqr[k] = float(iqr)

            self.state.calib_done = True

    def _update_baseline_ema(self, metrics: Dict[str, float]):
        boat_ok = self._boat_present(metrics)

        for k in self._all_calib_keys():
            if k.startswith("boat_") and (not boat_ok):
                continue
            if not self._metric_valid(metrics, k):
                continue

            x = float(metrics[k])
            old_med = float(self.state.ema_med.get(k, x))
            old_iqr = float(self.state.ema_iqr.get(k, self.iqr_floor))

            new_med = (1.0 - self.ema_alpha) * old_med + self.ema_alpha * x
            dev = abs(x - old_med)
            new_iqr = (1.0 - self.ema_alpha) * old_iqr + self.ema_alpha * max(dev, self.iqr_floor)

            self.state.ema_med[k] = float(new_med)
            self.state.ema_iqr[k] = float(max(new_iqr, self.iqr_floor))

    def update(
        self,
        metrics: Dict[str, float],
        learn_extra_block: bool = False,
    ) -> Optional[Dict[str, Any]]:
        if not self.state.schema_fields:
            self.state.schema_fields = list(metrics.keys())

        if not self.state.calib_done:
            self._calibration_step(metrics)
            return None

        boat_ok = self._boat_present(metrics)
        weighted_bads = []
        active_weights = []
        contrib = []

        for k in self.trust_metrics:
            if k.startswith("boat_") and (not boat_ok):
                continue
            if not self._metric_valid(metrics, k):
                continue

            med = float(self.state.ema_med.get(k, self.state.baseline_med.get(k, 0.0)))
            iqr = float(self.state.ema_iqr.get(k, self.state.baseline_iqr.get(k, self.iqr_floor)))
            z = self._robust_z(float(metrics[k]), med, iqr)
            pol = int(self.metric_polarity.get(k, 0))
            b = self._bad_deviation(z, pol)

            w = float(self.metric_weights.get(k, 1.0))
            weighted_bads.append(w * b)
            active_weights.append(w)
            contrib.append((k, w * b))

        if weighted_bads:
            weight_sum = max(float(np.sum(active_weights)), self.weight_sum_floor)
            bad_mean = float(np.sum(weighted_bads) / weight_sum)
        else:
            bad_mean = 0.0

        trust_curve = self._curve_score_from_baddev(bad_mean)

        xvec, x_missing_frac = self._build_xvec_and_missing_frac(metrics)
        if hasattr(self.model, "predict_proba"):
            perf_pred = float(self.model.predict_proba(xvec.reshape(1, -1))[0, 1])
        else:
            perf_pred = float(self.model.predict(xvec.reshape(1, -1))[0])
        perf_pred = clamp(perf_pred, 0.0, 1.0)
        trust_ml = perf_pred

        resid = float(abs(1.0 - perf_pred))
        self._update_residual_window(resid)
        if len(self.state.resid_window) >= 20:
            arr = np.asarray(self.state.resid_window, dtype=np.float32)
            med_r = float(np.median(arr))
            mad = float(np.median(np.abs(arr - med_r)) + 1e-6)
            trust_conf = clamp(1.0 - (mad / self.conf_mad_scale), 0.0, 1.0)
        else:
            trust_conf = 1.0

        beta_eff = self.beta * trust_conf if self.conf_fusion_enabled else self.beta
        trust_final_legacy = clamp((1.0 - beta_eff) * trust_curve + beta_eff * trust_ml, 0.0, 1.0)

        contrib.sort(key=lambda t: t[1], reverse=True)
        top = contrib[:3]
        curve_top_causes = ", ".join([f"{k}:{v:.3f}" for k, v in top]) if top else ""

        trust_curve_stream = trust_curve
        trust_final_stream = trust_final_legacy
        dom = ""
        unc_by_stream: Dict[str, float] = {}
        conf_by_stream: Dict[str, float] = {}
        bad_by_stream: Dict[str, float] = {}
        tc_by_stream: Dict[str, float] = {}
        stream_top: Dict[str, Any] = {}

        if self.stream_trust_enabled and self.stream_metric_map:
            per = per_stream_badness(
                self.stream_metric_map,
                metrics,
                self.state.ema_med,
                self.state.baseline_med,
                self.state.ema_iqr,
                self.state.baseline_iqr,
                self.metric_polarity,
                self.metric_weights,
                self.iqr_floor,
                self.weight_sum_floor,
                boat_ok,
            )
            s_curve_cfg = self.stream_cfg.get("stream_curve", {}) or {}
            fusion_w = s_curve_cfg.get("fusion_weights") or {}
            use_per_stream_k = bool(s_curve_cfg.get("use_per_stream_k", False))
            k_by_stream = s_curve_cfg.get("curve_k_by_stream") or {}

            trust_curve_by_stream: Dict[str, float] = {}
            for sid in self.stream_metric_map:
                bad_s, contrib_s = per[sid]
                u_s = uncertainty_from_bad_mean(bad_s, self.stream_cfg)
                c_s = confidence_from_uncertainty(u_s, self.stream_cfg)
                k_eff = float(k_by_stream.get(sid, self.curve_k)) if use_per_stream_k else float(self.curve_k)
                tc_s = trust_curve_from_bad_mean(bad_s, k_eff)
                trust_curve_by_stream[sid] = tc_s
                unc_by_stream[sid] = u_s
                conf_by_stream[sid] = c_s
                bad_by_stream[sid] = bad_s
                tc_by_stream[sid] = tc_s
                stream_top[sid] = ", ".join([f"{a}:{b:.3f}" for a, b in contrib_s[:3]])

            trust_curve_stream = fuse_stream_curves(trust_curve_by_stream, conf_by_stream, fusion_w)
            trust_final_stream = clamp(
                (1.0 - beta_eff) * trust_curve_stream + beta_eff * trust_ml, 0.0, 1.0
            )
            dom = dominant_stream(unc_by_stream)

        learn_allowed = False
        if self.learn_enabled:
            allow = True
            if trust_curve < self.learn_curve_min:
                allow = False
            if trust_conf < self.learn_conf_min:
                allow = False
            if x_missing_frac > self.learn_missing_max:
                allow = False
            if self.learn_alarm_block and (trust_final_legacy < self.alarm_threshold):
                allow = False
            if learn_extra_block:
                allow = False
            learn_allowed = allow
            if allow:
                self._update_baseline_ema(metrics)

        out: Dict[str, Any] = {
            "trust_final": trust_final_legacy,
            "trust_final_legacy": trust_final_legacy,
            "trust_curve": trust_curve,
            "trust_curve_legacy": trust_curve,
            "trust_ml": trust_ml,
            "trust_conf": trust_conf,
            "beta_eff": beta_eff,
            "perf_pred": perf_pred,
            "bad_mean": bad_mean,
            "x_missing_frac": x_missing_frac,
            "curve_top_causes": curve_top_causes,
            "learn_allowed": learn_allowed,
            "trust_curve_stream": trust_curve_stream,
            "trust_final_stream": trust_final_stream,
            "stream_uncertainty": unc_by_stream,
            "stream_confidence": conf_by_stream,
            "stream_bad_mean": bad_by_stream,
            "stream_trust_curve_component": tc_by_stream,
            "dominant_stream": dom,
            "stream_top_causes": stream_top,
        }
        return out