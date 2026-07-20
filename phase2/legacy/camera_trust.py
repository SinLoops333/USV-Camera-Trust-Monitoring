#!/usr/bin/env python3
# camera_trust.py — RGBD health + trust scorer (50/50 RGB vs DEPTH)
# Inputs:
#   RGB  : /a/cameras/front_left_camera/faulty/image_raw   (bgr8/rgb8/mono8)
#   Depth: /a/cameras/front_left_camera_depth/faulty/image_raw (32FC1, meters)
# Outputs:
#   /a/cameras/frame_health            (std_msgs/Float32)  [0..1]      (RGB fps/IO health)
#   /a/cameras/valid_depth_fraction    (std_msgs/Float32)  [0..1]
#   /a/cameras/saturation_pct          (std_msgs/Float32)  [0..100]
#   /a/cameras/trust_score             (std_msgs/Float32)  [0..1]      (0.5 * RGB + 0.5 * DEPTH)
#   /a/cameras/trust_detail            (std_msgs/String)
#   /a/cameras/status                  (std_msgs/String)

import rospy, collections, math, numpy as np
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, String
from cv_bridge import CvBridge

try:
    import cv2
except Exception:
    cv2 = None

def clamp(v, lo, hi): return max(lo, min(hi, v))

def piecewise(x, x0, x1, y0, y1):
    if x1 == x0: return y0
    t = (x - x0) / float(x1 - x0)
    return clamp(y0 + t * (y1 - y0), min(y0,y1), max(y0,y1))

class CameraTrust:
    def __init__(self):
        self.bridge = CvBridge()

        # Topics
        self.rgb_topic   = rospy.get_param("~rgb_topic",   "/a/cameras/front_left_camera/faulty/image_raw")
        self.depth_topic = rospy.get_param("~depth_topic", "/a/cameras/front_left_camera_depth/faulty/image_raw")

        # Rates / windows
        self.expected_rgb_fps = float(rospy.get_param("~expected_rgb_fps", 30.0))
        self.fps_window_sec   = float(rospy.get_param("~fps_window_sec", 2.0))

        # Depth validity
        self.depth_min_m     = float(rospy.get_param("~depth_min_m", 0.2))
        self.depth_max_m     = float(rospy.get_param("~depth_max_m", 30.0))
        self.nan_is_invalid  = bool(rospy.get_param("~nan_is_invalid", True))

        # Saturation thresholds (grayscale luminance)
        self.sat_low_thr     = int(rospy.get_param("~sat_low_thr", 5))     # near black
        self.sat_high_thr    = int(rospy.get_param("~sat_high_thr", 250))  # near white

        # RGB side combination: alpha_io * IO + alpha_sat * SAT; alphas sum to 1.0
        self.alpha_io        = float(rospy.get_param("~alpha_io", 0.7))
        self.alpha_sat       = float(rospy.get_param("~alpha_sat", 0.3))

        # Publishers
        self.pub_io     = rospy.Publisher("/a/cameras/frame_health",         Float32, queue_size=10)
        self.pub_valid  = rospy.Publisher("/a/cameras/valid_depth_fraction", Float32, queue_size=10)
        self.pub_sat    = rospy.Publisher("/a/cameras/saturation_pct",       Float32, queue_size=10)
        self.pub_trust  = rospy.Publisher("/a/cameras/trust_score",          Float32, queue_size=10)
        self.pub_detail = rospy.Publisher("/a/cameras/trust_detail",         String,  queue_size=10)
        self.pub_status = rospy.Publisher("/a/cameras/status",               String,  queue_size=10)

        # State
        self.rgb_stamps = collections.deque()
        self.valid_depth_frac = float('nan')
        self.saturation_pct   = float('nan')
        self.frame_health     = float('nan')

        # Subs
        rospy.Subscriber(self.rgb_topic,   Image, self._on_rgb,   queue_size=10)
        rospy.Subscriber(self.depth_topic, Image, self._on_depth, queue_size=10)

        # Timer
        self.timer = rospy.Timer(rospy.Duration(0.2), self._tick)  # 5 Hz

        rospy.loginfo("camera_trust listening:\n  RGB  : %s\n  DEPTH: %s", self.rgb_topic, self.depth_topic)

    # ----------------- Callbacks -----------------
    def _on_rgb(self, msg: Image):
        # fps stamps
        now = msg.header.stamp if msg.header.stamp.to_sec() > 0 else rospy.Time.now()
        self.rgb_stamps.append(now.to_sec())
        cutoff = rospy.Time.now().to_sec() - self.fps_window_sec
        while self.rgb_stamps and self.rgb_stamps[0] < cutoff:
            self.rgb_stamps.popleft()

        # saturation %
        try:
            cv = self._to_bgr8(msg)
            if cv is None:
                return
            if cv2 is not None:
                y = cv2.cvtColor(cv, cv2.COLOR_BGR2GRAY)
            else:
                y = (0.114*cv[:,:,0] + 0.587*cv[:,:,1] + 0.299*cv[:,:,2]).astype(np.uint8)
            total = float(y.size)
            sat_mask = (y <= self.sat_low_thr) | (y >= self.sat_high_thr)
            self.saturation_pct = 100.0 * (np.count_nonzero(sat_mask) / total) if total > 0 else float('nan')
        except Exception as e:
            rospy.logwarn_throttle(2.0, "camera_trust RGB error: %s", str(e))

    def _on_depth(self, msg: Image):
        try:
            d = self.bridge.imgmsg_to_cv2(msg, desired_encoding="32FC1")
            valid = np.isfinite(d) if self.nan_is_invalid else np.ones_like(d, dtype=bool)
            valid &= (d >= self.depth_min_m) & (d <= self.depth_max_m)
            total = float(d.size)
            self.valid_depth_frac = (np.count_nonzero(valid) / total) if total > 0 else float('nan')
        except Exception as e:
            rospy.logwarn_throttle(2.0, "camera_trust DEPTH error: %s", str(e))

    # ----------------- Helpers -----------------
    def _to_bgr8(self, msg: Image):
        enc = (msg.encoding or "").lower()
        try:
            if enc == "bgr8":
                return self.bridge.imgmsg_to_cv2(msg, "bgr8")
            if enc == "rgb8":
                cv = self.bridge.imgmsg_to_cv2(msg, "rgb8")
                return cv[:, :, ::-1]
            if enc in ("mono8", "8uc1"):
                cvm = self.bridge.imgmsg_to_cv2(msg, "mono8")
                return np.repeat(cvm[:, :, None], 3, axis=2)
            # fallback
            cv = self.bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            if cv.ndim == 2:
                return np.repeat(cv[:, :, None], 3, axis=2).astype(np.uint8, copy=False)
            if cv.ndim == 3 and cv.shape[2] >= 3:
                return cv[:, :, :3].astype(np.uint8, copy=False)
            return None
        except Exception:
            return None

    def _compute_frame_health(self):
        if len(self.rgb_stamps) < 2:
            return float('nan')
        duration = self.rgb_stamps[-1] - self.rgb_stamps[0]
        if duration <= 0:
            return float('nan')
        fps = (len(self.rgb_stamps) - 1) / duration
        if self.expected_rgb_fps <= 0:
            return float('nan')
        pct = fps / self.expected_rgb_fps
        if pct >= 0.95:
            io = 1.0
        elif pct >= 0.80:
            io = piecewise(pct, 0.80, 0.95, 0.70, 1.00)
        elif pct > 0.0:
            io = piecewise(pct, 0.00, 0.80, 0.30, 0.70)
        else:
            io = 0.30
        return float(clamp(io, 0.0, 1.0))

    def _valid_to_trust(self, frac):
        if not np.isfinite(frac):
            return float('nan')
        if frac >= 0.75:
            return 1.0
        if frac >= 0.50:
            return piecewise(frac, 0.50, 0.75, 0.60, 0.95)
        return 0.30

    def _sat_to_trust(self, pct):
        if not np.isfinite(pct):
            return float('nan')
        if pct <= 2.0:
            return 1.0
        if pct <= 10.0:
            return piecewise(pct, 2.0, 10.0, 1.0, 0.6)
        return 0.30

    # ----------------- Reporting -----------------
    def _tick(self, _evt):
        # IO health (RGB fps)
        io = self._compute_frame_health()
        if np.isfinite(io): self.pub_io.publish(Float32(io))

        # Depth trust
        vf = self.valid_depth_frac
        if np.isfinite(vf): self.pub_valid.publish(Float32(float(vf)))
        depth_trust = self._valid_to_trust(vf)

        # RGB trust (alpha_io * IO_trust + alpha_sat * SAT_trust)
        sp = self.saturation_pct
        if np.isfinite(sp): self.pub_sat.publish(Float32(float(sp)))
        io_trust  = io if np.isfinite(io) else float('nan')
        sat_trust = self._sat_to_trust(sp)

        # Normalize alphas over available parts
        rgb_parts, rgb_weights = [], []
        if np.isfinite(io_trust):  rgb_parts.append(io_trust);  rgb_weights.append(self.alpha_io)
        if np.isfinite(sat_trust): rgb_parts.append(sat_trust); rgb_weights.append(self.alpha_sat)
        if rgb_parts and sum(rgb_weights) > 0:
            wsum = sum(rgb_weights)
            rgb_trust = float(sum(p * w / wsum for p, w in zip(rgb_parts, rgb_weights)))
        else:
            rgb_trust = float('nan')

        # Final trust: 50% RGB, 50% DEPTH (renormalize if one side missing)
        final_parts, final_weights = [], []
        if np.isfinite(rgb_trust):   final_parts.append(rgb_trust);   final_weights.append(0.5)
        if np.isfinite(depth_trust): final_parts.append(depth_trust); final_weights.append(0.5)
        if final_parts and sum(final_weights) > 0:
            wsum = sum(final_weights)
            trust = float(sum(p * w / wsum for p, w in zip(final_parts, final_weights)))
            self.pub_trust.publish(Float32(trust))
        else:
            trust = float('nan')

        # Detail + status
        detail = f"RGB(io={io_trust if np.isfinite(io_trust) else -1:.2f}, sat%={sp if np.isfinite(sp) else -1:.2f}) " \
                 f"DEPTH(valid={vf if np.isfinite(vf) else -1:.3f}) trust={trust if np.isfinite(trust) else -1:.2f}"
        self.pub_detail.publish(String(detail))

        status_bits = []
        if not np.isfinite(io_trust): status_bits.append("IO:NA")
        elif io_trust < 0.5:          status_bits.append("IO:degraded")
        if not np.isfinite(vf):       status_bits.append("Depth:NA")
        elif vf < 0.5:                status_bits.append("Depth:low-valid")
        if not np.isfinite(sp):       status_bits.append("Sat:NA")
        elif sp > 10.0:               status_bits.append("Sat:high")
        if not status_bits: status_bits = ["OK"]
        self.pub_status.publish(String(", ".join(status_bits)))

if __name__ == "__main__":
    rospy.init_node("camera_trust", anonymous=False)
    CameraTrust()
    rospy.spin()



