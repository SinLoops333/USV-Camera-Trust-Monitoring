#!/usr/bin/env python3
import json
import os
import threading
from collections import deque
from typing import Dict, List, Any, Tuple

import rospy
from std_msgs.msg import String, Bool, Float32, Float32MultiArray, UInt32

from adaptive_trust_engine import AdaptiveTrustEngine


def _load_metric_weights_yaml(path: str) -> Dict[str, float]:
    """Load metric_weights from a YAML file (pure-Python, no PyYAML needed).

    Expected format::

        metric_weights:
          mask_iou_prev: 1.23
          mask_flip_frac: 0.87
    """
    weights: Dict[str, float] = {}
    if not path or not os.path.isfile(path):
        return weights
    in_block = False
    with open(path, "r") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("#") or not stripped:
                continue
            if stripped == "metric_weights:" or stripped.startswith("metric_weights:"):
                in_block = True
                continue
            if in_block:
                if not line[0].isspace():
                    break
                parts = stripped.split(":", 1)
                if len(parts) == 2:
                    key = parts[0].strip()
                    try:
                        val = float(parts[1].strip())
                        weights[key] = val
                    except ValueError:
                        pass
    return weights


def _default_package_config(rel: str) -> str:
    try:
        import rospkg

        return os.path.join(rospkg.RosPack().get_path("4WD_description"), "src", "camera", "config", rel)
    except Exception:
        here = os.path.dirname(os.path.abspath(__file__))
        return os.path.normpath(os.path.join(here, "..", "config", rel))


def _load_profile_thresholds(profiles_dir: str) -> Dict[str, Dict[str, float]]:
    """Load alarm_thresholds from every profile JSON in *profiles_dir*."""
    result: Dict[str, Dict[str, float]] = {}
    if not profiles_dir or not os.path.isdir(profiles_dir):
        return result
    for fn in sorted(os.listdir(profiles_dir)):
        if not fn.endswith(".json"):
            continue
        name = os.path.splitext(fn)[0]
        try:
            with open(os.path.join(profiles_dir, fn), "r") as f:
                d = json.load(f)
            thr = d.get("alarm_thresholds")
            if isinstance(thr, dict) and thr:
                result[name] = {k: float(v) for k, v in thr.items()}
        except Exception:
            pass
    return result


class AdaptiveTrustNodeVec:
    def __init__(self):
        self.model_path = rospy.get_param("~model", "")
        self.feature_list_csv = rospy.get_param("~feature_list_csv", "")
        self.init_state_path = rospy.get_param("~init_state", "")
        self.state_path = rospy.get_param("~state", "")
        self.out_csv = rospy.get_param("~out_csv", "")
        self.phenomenon = rospy.get_param("~phenomenon", "run")
        self.level = rospy.get_param("~level", "unknown")

        self.learn_enabled = bool(rospy.get_param("~learn_enabled", False))
        self.calib_samples = int(rospy.get_param("~calib_samples", 300))

        self.boat_det_min = float(rospy.get_param("~boat_det_min", 0.05))
        self.boat_conf_min = float(rospy.get_param("~boat_conf_min", 0.05))
        self.track_iou_min = float(rospy.get_param("~track_iou_min", 0.01))
        self.conf_mad_scale = float(rospy.get_param("~conf_mad_scale", 0.10))
        self.conf_fusion_enabled = bool(rospy.get_param("~conf_fusion_enabled", True))

        # Adaptation gating thresholds
        self.learn_conf_min = float(rospy.get_param("~learn_conf_min", 0.70))
        self.learn_missing_max = float(rospy.get_param("~learn_missing_max", 0.05))
        self._learn_switch_cooldown = int(rospy.get_param("~learn_switch_cooldown", 30))
        self._frames_since_switch: int = self._learn_switch_cooldown

        # Alarm thresholds (launch-level defaults, overridable by profile)
        self._default_alarm_threshold = float(rospy.get_param("~alarm_threshold", 0.68))
        self._default_warn_threshold = float(rospy.get_param("~warn_threshold", self._default_alarm_threshold + 0.02))
        self._default_alert_threshold = float(rospy.get_param("~alert_threshold", self._default_alarm_threshold))
        self._default_hard_threshold = float(rospy.get_param("~hard_threshold", max(0.0, self._default_alarm_threshold - 0.08)))

        self.alarm_threshold = self._default_alarm_threshold
        self.warn_threshold = self._default_warn_threshold
        self.alert_threshold = self._default_alert_threshold
        self.hard_threshold = self._default_hard_threshold

        # Reason-flag thresholds for alarm_reason bitmask
        self.reason_curve_min = float(rospy.get_param("~reason_curve_min", 0.70))
        self.reason_ml_min = float(rospy.get_param("~reason_ml_min", 0.65))
        self.reason_conf_min = float(rospy.get_param("~reason_conf_min", 0.50))
        self.reason_badmean_max = float(rospy.get_param("~reason_badmean_max", 1.25))

        # Alarm persistence / hysteresis (N-of-M window)
        self._alarm_window_size = int(rospy.get_param("~alarm_persist_window", 5))
        self._alarm_escalate_n = int(rospy.get_param("~alarm_escalate_n", 3))
        self._alarm_deescalate_n = int(rospy.get_param("~alarm_deescalate_n", 2))
        self._alarm_history: deque = deque(maxlen=max(self._alarm_window_size, 1))
        self._persisted_alarm_level: int = 0

        # Profile-specific thresholds
        self._profiles_dir = rospy.get_param("~profiles_dir", "")
        self._profile_thresholds = _load_profile_thresholds(self._profiles_dir)
        self._active_profile: str = ""

        # Profile build params (kept for runs)
        self.profile_mode = bool(rospy.get_param("~profile_mode", False))
        self.profile_use_all_schema = bool(rospy.get_param("~profile_use_all_schema", False))

        # Metric weights (from offline compute_metric_weights.py)
        self._metric_weights_yaml = rospy.get_param("~metric_weights_yaml", "")
        self._metric_weights = _load_metric_weights_yaml(self._metric_weights_yaml)

        self.stream_trust_enabled = bool(rospy.get_param("~stream_trust_enabled", False))
        self.trust_fusion_mode = str(rospy.get_param("~trust_fusion_mode", "legacy")).strip().lower()
        if self.trust_fusion_mode not in ("legacy", "stream", "compare"):
            rospy.logwarn("Invalid trust_fusion_mode '%s'; using legacy", self.trust_fusion_mode)
            self.trust_fusion_mode = "legacy"
        self.trust_active_branch = str(rospy.get_param("~trust_active_branch", "stream")).strip().lower()
        if self.trust_active_branch not in ("legacy", "stream"):
            rospy.logwarn("Invalid trust_active_branch '%s'; using stream", self.trust_active_branch)
            self.trust_active_branch = "stream"
        self.stream_phase1_yaml = str(
            rospy.get_param("~stream_phase1_yaml", _default_package_config("trust_phase1.yaml"))
        ).strip()
        self.trust_diagnostics_topic = str(rospy.get_param("~trust_diagnostics_topic", "/camera/trust_diagnostics")).strip()

        if self.trust_fusion_mode in ("stream", "compare") and not self.stream_trust_enabled:
            rospy.logwarn(
                "trust_fusion_mode=%s but stream_trust_enabled=false; "
                "stream trust mirrors legacy until streams are enabled.",
                self.trust_fusion_mode,
            )

        self._lock = threading.Lock()
        self._shutting_down = False
        self._frame_count: int = 0
        self._state_save_interval: int = 30
        self.schema_fields: List[str] = []

        self._csv_fh = None
        self._csv_header_written = False

        self.engine = AdaptiveTrustEngine(
            model_path=self.model_path,
            feature_list_csv=self.feature_list_csv,
            calib_samples=self.calib_samples,
            learn_enabled=self.learn_enabled,
            learn_conf_min=self.learn_conf_min,
            learn_missing_max=self.learn_missing_max,
            boat_det_min=self.boat_det_min,
            boat_conf_min=self.boat_conf_min,
            track_iou_min=self.track_iou_min,
            conf_mad_scale=self.conf_mad_scale,
            conf_fusion_enabled=self.conf_fusion_enabled,
            alarm_threshold=self.alarm_threshold,
            metric_weights=self._metric_weights or None,
            stream_trust_enabled=self.stream_trust_enabled,
            stream_phase1_yaml=self.stream_phase1_yaml if self.stream_trust_enabled else "",
        )

        # Load init_state if provided
        if self.init_state_path:
            try:
                self.engine.load_state(self.init_state_path)
                rospy.loginfo("Loaded init_state: %s", self.init_state_path)
            except Exception as e:
                rospy.logwarn("Failed to load init_state %s: %s", self.init_state_path, str(e))

        # Resume state if exists
        if self.state_path and os.path.exists(self.state_path):
            try:
                self.engine.load_state(self.state_path)
                rospy.loginfo("Resumed state: %s", self.state_path)
            except Exception as e:
                rospy.logwarn("Failed to resume state %s: %s", self.state_path, str(e))

        # Publishers
        self.pub_trust_final = rospy.Publisher("/camera/trust_final", Float32, queue_size=10)
        self.pub_trust_alarm = rospy.Publisher("/camera/trust_alarm", Bool, queue_size=10)
        self.pub_trust_components = rospy.Publisher("/camera/trust_components", Float32MultiArray, queue_size=10)
        self.pub_x_missing = rospy.Publisher("/camera/x_missing_frac", Float32, queue_size=10)

        # Alarm topics (UInt32 to match baseline manager)
        self.pub_alarm_level = rospy.Publisher("/camera/alarm_level", UInt32, queue_size=10)
        self.pub_alarm_reason = rospy.Publisher("/camera/alarm_reason", UInt32, queue_size=10)

        self.pub_curve_causes = rospy.Publisher("/camera/curve_top_causes", String, queue_size=10)

        self.pub_trust_final_legacy = rospy.Publisher("/camera/trust_final_legacy", Float32, queue_size=10)
        self.pub_trust_final_stream = rospy.Publisher("/camera/trust_final_stream", Float32, queue_size=10)
        self.pub_trust_diagnostics = (
            rospy.Publisher(self.trust_diagnostics_topic, String, queue_size=10)
            if self.trust_diagnostics_topic
            else None
        )

        # Subscribers
        self.sub_schema = rospy.Subscriber("/camera/ai_metrics_schema", String, self._on_schema, queue_size=10)
        self.sub_vec = rospy.Subscriber("/camera/ai_metrics_vec", Float32MultiArray, self._on_vec, queue_size=10)
        self.sub_active_profile = rospy.Subscriber("/camera/active_profile", String, self._on_active_profile, queue_size=10)

        rospy.on_shutdown(self._on_shutdown)
        if self._profile_thresholds:
            rospy.loginfo("Loaded profile thresholds for: %s", ", ".join(sorted(self._profile_thresholds.keys())))
        if self._metric_weights:
            rospy.loginfo("Loaded metric weights for: %s", ", ".join(sorted(self._metric_weights.keys())))
        rospy.loginfo(
            "camera_adaptive_trust_node_vec ready. profile_mode=%s stream_trust=%s fusion=%s",
            str(self.profile_mode),
            str(self.stream_trust_enabled),
            self.trust_fusion_mode,
        )

    def _ensure_csv_open(self):
        if not self.out_csv:
            return
        if self._csv_fh is not None:
            return
        os.makedirs(os.path.dirname(self.out_csv), exist_ok=True)
        self._csv_fh = open(self.out_csv, "a", buffering=1)

    def _write_csv_header_if_needed(self, cols: List[str]):
        if self._csv_fh is None or self._csv_header_written:
            return
        self._csv_fh.write(",".join(cols) + "\n")
        self._csv_header_written = True

    def _safe_csv_write_row(self, row: Dict[str, Any], cols: List[str]):
        if self._shutting_down or self._csv_fh is None or self._csv_fh.closed:
            return
        parts = []
        for c in cols:
            v = row.get(c, "")
            if isinstance(v, float):
                parts.append(f"{v:.6f}")
            else:
                parts.append(str(v))
        self._csv_fh.write(",".join(parts) + "\n")

    def _alarm_from_trust(
        self,
        trust_final: float,
        trust_curve: float,
        trust_ml: float,
        trust_conf: float,
        bad_mean: float,
    ) -> Tuple[int, int, bool]:
        reason = 0
        level = 0

        if trust_final < self.warn_threshold:
            reason |= (1 << 0)
            level = max(level, 1)
        if trust_final < self.alert_threshold:
            reason |= (1 << 1)
            level = max(level, 2)
        if trust_final < self.hard_threshold:
            reason |= (1 << 2)
            level = max(level, 3)

        if trust_curve < self.reason_curve_min:
            reason |= (1 << 3)
        if trust_ml < self.reason_ml_min:
            reason |= (1 << 4)
        if trust_conf < self.reason_conf_min:
            reason |= (1 << 5)
        if bad_mean > self.reason_badmean_max:
            reason |= (1 << 6)

        alarm_bool = (trust_final < self.alarm_threshold)
        return level, reason, alarm_bool

    def _persist_alarm_level(self, raw_level: int) -> int:
        """Apply N-of-M temporal persistence with hysteresis.

        Escalation requires ``escalate_n`` of the last ``window_size`` raw
        frames at or above a given level.  De-escalation requires the count to
        drop below ``deescalate_n`` (which is <= ``escalate_n``), creating a
        hysteresis band that prevents single-frame chatter.
        """
        self._alarm_history.append(raw_level)

        persisted = 0
        for lvl in (1, 2, 3):
            count = sum(1 for x in self._alarm_history if x >= lvl)
            threshold = (
                self._alarm_deescalate_n
                if self._persisted_alarm_level >= lvl
                else self._alarm_escalate_n
            )
            if count >= threshold:
                persisted = lvl

        self._persisted_alarm_level = persisted
        return persisted

    def _apply_profile_thresholds(self, profile_name: str):
        """Apply alarm thresholds from a named profile, or revert to defaults."""
        thr = self._profile_thresholds.get(profile_name)
        if thr:
            self.warn_threshold = thr.get("warn_threshold", self._default_warn_threshold)
            self.alert_threshold = thr.get("alert_threshold", self._default_alert_threshold)
            self.hard_threshold = thr.get("hard_threshold", self._default_hard_threshold)
            self.alarm_threshold = thr.get("alarm_threshold", self._default_alarm_threshold)
        else:
            self.warn_threshold = self._default_warn_threshold
            self.alert_threshold = self._default_alert_threshold
            self.hard_threshold = self._default_hard_threshold
            self.alarm_threshold = self._default_alarm_threshold
        self.engine.set_alarm_threshold(self.alarm_threshold)

    def _on_active_profile(self, msg: String):
        name = msg.data.strip()
        if not name or name == self._active_profile:
            return
        with self._lock:
            prev = self._active_profile
            self._active_profile = name
            self._apply_profile_thresholds(name)
            if prev:
                self._frames_since_switch = 0
                rospy.loginfo(
                    "Profile thresholds updated: %s -> %s  warn=%.2f alert=%.2f hard=%.2f",
                    prev, name, self.warn_threshold, self.alert_threshold, self.hard_threshold,
                )

    def _on_schema(self, msg: String):
        with self._lock:
            s = msg.data.strip()
            self.schema_fields = [x.strip() for x in s.split(",") if x.strip()]
            self.engine.set_schema_fields(self.schema_fields)

    def _on_vec(self, msg: Float32MultiArray):
        with self._lock:
            if self._shutting_down:
                return
            if not self.schema_fields:
                return

            vec = list(msg.data)
            if len(vec) != len(self.schema_fields):
                rospy.logwarn_throttle(2.0, "schema/vec length mismatch: %d vs %d",
                                       len(self.schema_fields), len(vec))
                return

            metrics = {k: float(v) for k, v in zip(self.schema_fields, vec)}

            switch_block = self._frames_since_switch < self._learn_switch_cooldown
            self._frames_since_switch = min(self._frames_since_switch + 1, self._learn_switch_cooldown)

            out = self.engine.update(metrics, learn_extra_block=switch_block)

            if out is None:
                self._frame_count += 1
                if self.state_path and (self._frame_count % self._state_save_interval == 0):
                    try:
                        self.engine.save_state(self.state_path)
                    except Exception:
                        pass
                return

            trust_final_legacy = float(out.get("trust_final_legacy", out.get("trust_final", 0.0)))
            trust_final_stream = float(out.get("trust_final_stream", trust_final_legacy))
            trust_curve_stream = float(out.get("trust_curve_stream", out.get("trust_curve", 0.0)))
            trust_curve = float(out.get("trust_curve", 0.0))
            trust_ml = float(out.get("trust_ml", 0.0))
            trust_conf = float(out.get("trust_conf", 0.0))
            beta_eff = float(out.get("beta_eff", 0.0))
            perf_pred = float(out.get("perf_pred", 0.0))
            bad_mean = float(out.get("bad_mean", 0.0))
            x_missing_frac = float(out.get("x_missing_frac", 0.0))
            learn_allowed = bool(out.get("learn_allowed", False))

            if self.trust_fusion_mode == "stream":
                trust_active = trust_final_stream
            elif self.trust_fusion_mode == "compare":
                trust_active = (
                    trust_final_stream if self.trust_active_branch == "stream" else trust_final_legacy
                )
            else:
                trust_active = trust_final_legacy

            raw_alarm_level, alarm_reason, alarm_bool = self._alarm_from_trust(
                trust_active, trust_curve, trust_ml, trust_conf, bad_mean
            )
            alarm_level = self._persist_alarm_level(raw_alarm_level)
            alarm_bool = alarm_level > 0

            self.pub_trust_final.publish(Float32(trust_active))
            self.pub_trust_final_legacy.publish(Float32(trust_final_legacy))
            self.pub_trust_final_stream.publish(Float32(trust_final_stream))
            self.pub_trust_alarm.publish(Bool(bool(alarm_bool)))

            comp = Float32MultiArray()
            comp.data = [trust_curve, trust_ml, trust_conf, beta_eff, perf_pred, bad_mean]
            self.pub_trust_components.publish(comp)

            self.pub_x_missing.publish(Float32(x_missing_frac))

            self.pub_alarm_level.publish(UInt32(int(alarm_level)))
            self.pub_alarm_reason.publish(UInt32(int(alarm_reason)))

            causes = out.get("curve_top_causes", "")
            if causes:
                self.pub_curve_causes.publish(String(str(causes)))

            su = out.get("stream_uncertainty") or {}
            sc = out.get("stream_confidence") or {}
            sb = out.get("stream_bad_mean") or {}
            dominant_stream = str(out.get("dominant_stream", "") or "")
            stream_top = out.get("stream_top_causes") or {}

            if self.pub_trust_diagnostics is not None:
                try:
                    diag = {
                        "trust_fusion_mode": self.trust_fusion_mode,
                        "trust_active_branch": self.trust_active_branch,
                        "trust_final_active": trust_active,
                        "trust_final_legacy": trust_final_legacy,
                        "trust_final_stream": trust_final_stream,
                        "trust_curve_legacy": trust_curve,
                        "trust_curve_stream": trust_curve_stream,
                        "dominant_stream": dominant_stream,
                        "stream_uncertainty": su,
                        "stream_confidence": sc,
                        "stream_bad_mean": sb,
                        "stream_top_causes": stream_top,
                        "alarm_level": int(alarm_level),
                        "raw_alarm_level": int(raw_alarm_level),
                        "alarm_reason": int(alarm_reason),
                    }
                    self.pub_trust_diagnostics.publish(String(data=json.dumps(diag, sort_keys=True)))
                except Exception:
                    pass

            self._frame_count += 1
            if self.state_path and (self._frame_count % self._state_save_interval == 0):
                try:
                    self.engine.save_state(self.state_path)
                except Exception as e:
                    rospy.logwarn_throttle(2.0, "save_state failed: %s", str(e))

            self._ensure_csv_open()
            cols = [
                "ros_time", "phenomenon", "level",
                "trust_final", "trust_final_legacy", "trust_final_stream", "trust_curve_stream",
                "trust_fusion_mode",
                "trust_curve", "trust_ml", "trust_conf",
                "beta_eff", "perf_pred", "bad_mean", "x_missing_frac",
                "u_seg", "u_det", "u_run", "c_seg", "c_det", "c_run",
                "dominant_stream",
                "alarm", "raw_alarm_level", "alarm_level", "alarm_reason",
                "calib_count", "learn_allowed",
            ]
            self._write_csv_header_if_needed(cols)

            row = {
                "ros_time": metrics.get("ros_time", rospy.get_time()),
                "phenomenon": self.phenomenon,
                "level": self.level,
                "trust_final": trust_active,
                "trust_final_legacy": trust_final_legacy,
                "trust_final_stream": trust_final_stream,
                "trust_curve_stream": trust_curve_stream,
                "trust_fusion_mode": self.trust_fusion_mode,
                "trust_curve": trust_curve,
                "trust_ml": trust_ml,
                "trust_conf": trust_conf,
                "beta_eff": beta_eff,
                "perf_pred": perf_pred,
                "bad_mean": bad_mean,
                "x_missing_frac": x_missing_frac,
                "u_seg": float(su.get("segmentation", 0.0)),
                "u_det": float(su.get("detection", 0.0)),
                "u_run": float(su.get("runtime_health", 0.0)),
                "c_seg": float(sc.get("segmentation", 0.0)),
                "c_det": float(sc.get("detection", 0.0)),
                "c_run": float(sc.get("runtime_health", 0.0)),
                "dominant_stream": dominant_stream,
                "alarm": int(bool(alarm_bool)),
                "raw_alarm_level": int(raw_alarm_level),
                "alarm_level": int(alarm_level),
                "alarm_reason": int(alarm_reason),
                "calib_count": int(self.engine.state.calib_count),
                "learn_allowed": int(learn_allowed),
            }
            self._safe_csv_write_row(row, cols)

    def _on_shutdown(self):
        with self._lock:
            self._shutting_down = True

            if self.state_path:
                try:
                    self.engine.save_state(self.state_path)
                except Exception:
                    pass

            try:
                if self.sub_schema is not None:
                    self.sub_schema.unregister()
                if self.sub_vec is not None:
                    self.sub_vec.unregister()
                if self.sub_active_profile is not None:
                    self.sub_active_profile.unregister()
            except Exception:
                pass

            try:
                if self._csv_fh is not None and (not self._csv_fh.closed):
                    self._csv_fh.flush()
                    self._csv_fh.close()
            except Exception:
                pass
            self._csv_fh = None


def main():
    rospy.init_node("camera_adaptive_trust_node_vec", anonymous=False)
    AdaptiveTrustNodeVec()
    rospy.spin()


if __name__ == "__main__":
    main()
