#!/usr/bin/env python3
# camera_logger.py (no trust fields)

import os, csv, math, signal, rospy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, String

def ensure_dir(path: str):
    """Create a directory if it doesn't exist (path can be file or dir)."""
    # If path looks like a file, use its dirname; if it's a dir, use it.
    p = path if os.path.isdir(path) or path.endswith(os.sep) else os.path.dirname(path)
    if p and not os.path.exists(p):
        os.makedirs(p, exist_ok=True)

def next_increment_path(dirpath, prefix="camera", ext=".csv"):
    ensure_dir(dirpath + os.sep)  # ensure directory itself exists
    n = 1
    while True:
        fname = f"{prefix}_{n:04d}{ext}"
        full = os.path.join(dirpath, fname)
        if not os.path.exists(full):
            return full
        n += 1

class CamLogger:
    def __init__(self):
        # ---------- Params ----------
        self.rgb_topic    = rospy.get_param("~rgb_topic",   "/a/cameras/front_left_camera/faulty/image_raw")
        self.depth_topic  = rospy.get_param("~depth_topic", "/a/cameras/front_left_camera_depth/faulty/image_raw")

        self.frame_health_topic = rospy.get_param("~frame_health_topic",   "/a/cameras/frame_health")
        self.valid_frac_topic   = rospy.get_param("~valid_depth_fraction", "/a/cameras/valid_depth_fraction")
        self.sat_pct_topic      = rospy.get_param("~saturation_pct",       "/a/cameras/saturation_pct")
        self.status_topic       = rospy.get_param("~status",               "/a/cameras/status")

        self.log_rate_hz  = float(rospy.get_param("~log_rate_hz", 5.0))
        _here = os.path.dirname(os.path.abspath(__file__))
        self.out_dir      = rospy.get_param("~out_dir", os.path.join(_here, "cam_csv"))
        sep_param         = str(rospy.get_param("~csv_separator", ","))
        self.csv_sep      = sep_param[0] if sep_param else ","  # force single-char delimiter

        # ---------- State ----------
        self.last_rgb_stamp   = math.nan
        self.last_depth_stamp = math.nan
        self.last_frame_health = math.nan
        self.last_valid_frac   = math.nan
        self.last_sat_pct      = math.nan
        self.last_status       = ""

        # ---------- Subs ----------
        rospy.Subscriber(self.rgb_topic,   Image,  self._cb_rgb,   queue_size=10)
        rospy.Subscriber(self.depth_topic, Image,  self._cb_depth, queue_size=10)
        rospy.Subscriber(self.frame_health_topic, Float32, self._cb_frame_health, queue_size=10)
        rospy.Subscriber(self.valid_frac_topic,   Float32, self._cb_valid_frac,   queue_size=10)
        rospy.Subscriber(self.sat_pct_topic,      Float32, self._cb_sat_pct,      queue_size=10)
        rospy.Subscriber(self.status_topic,       String,  self._cb_status,       queue_size=10)

        # ---------- CSV ----------
        out_path = next_increment_path(self.out_dir, prefix="camera", ext=".csv")
        ensure_dir(out_path)
        self.csv_file = open(out_path, "w", newline="")
        self.writer   = csv.writer(self.csv_file, delimiter=self.csv_sep)
        self.writer.writerow(self._header())
        self.csv_file.flush()

        # ---------- Timer & shutdown ----------
        self.timer = rospy.Timer(rospy.Duration(1.0 / self.log_rate_hz), self._tick)
        rospy.on_shutdown(self._shutdown)
        signal.signal(signal.SIGINT, self._sigint)
        try:
            signal.signal(signal.SIGTERM, self._sigint)
        except Exception:
            pass

        rospy.loginfo("Camera logger (no-trust) writing to: %s (%.2f Hz)", out_path, self.log_rate_hz)

    # --------- Callbacks ---------
    def _cb_rgb(self, msg: Image):
        self.last_rgb_stamp = float(getattr(msg.header, "stamp", rospy.Time()).to_sec() or math.nan)

    def _cb_depth(self, msg: Image):
        self.last_depth_stamp = float(getattr(msg.header, "stamp", rospy.Time()).to_sec() or math.nan)

    def _cb_frame_health(self, msg: Float32): self.last_frame_health = float(getattr(msg, "data", math.nan))
    def _cb_valid_frac(self, msg: Float32):   self.last_valid_frac   = float(getattr(msg, "data", math.nan))
    def _cb_sat_pct(self, msg: Float32):      self.last_sat_pct      = float(getattr(msg, "data", math.nan))
    def _cb_status(self, msg: String):        self.last_status       = str(getattr(msg, "data", ""))

    # --------- CSV ----------
    def _header(self):
        return [
            "ros_time",
            "rgb_stamp",
            "depth_stamp",
            "frame_health",
            "valid_depth_fraction",
            "saturation_pct",
            "status",
        ]

    def _tick(self, _evt):
        try:
            row = [
                rospy.Time.now().to_sec(),
                self.last_rgb_stamp,
                self.last_depth_stamp,
                self.last_frame_health,
                self.last_valid_frac,
                self.last_sat_pct,
                self.last_status,
            ]
            self.writer.writerow(row)
            self.csv_file.flush()
        except Exception as e:
            rospy.logwarn_throttle(2.0, "camera_logger write error: %s", str(e))

    # --------- Shutdown ----------
    def _shutdown(self):
        try: self.timer.shutdown()
        except Exception: pass
        try:
            self.csv_file.flush()
            self.csv_file.close()
        except Exception: pass

    def _sigint(self, *_):
        rospy.signal_shutdown("Signal received")

if __name__ == "__main__":
    rospy.init_node("camera_logger", anonymous=False)
    CamLogger()
    rospy.spin()



