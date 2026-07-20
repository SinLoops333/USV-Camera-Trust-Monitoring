#!/usr/bin/env python3
"""
camera.py

Compressed RGB fault injector for marine camera experiments.

IN:
  /center_camera/image_color/compressed        (sensor_msgs/CompressedImage)

OUT:
  configurable via ~out_topic                  (sensor_msgs/CompressedImage)

All effects are controlled by params. No albumentations dependency.
"""

import random
import collections
from dataclasses import dataclass

import numpy as np
import rospy
import cv2
from sensor_msgs.msg import CompressedImage


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


class DelayQ:
    def __init__(self, maxlen=256, secs=0.0):
        self.q = collections.deque(maxlen=maxlen)
        self.delay = rospy.Duration.from_sec(max(float(secs), 0.0))

    def set_delay(self, secs):
        self.delay = rospy.Duration.from_sec(max(float(secs), 0.0))

    def push(self, msg):
        self.q.append((rospy.Time.now(), msg))

    def pop_ready(self):
        now = rospy.Time.now()
        out = []
        while self.q and (now - self.q[0][0]) >= self.delay:
            _, item = self.q.popleft()
            out.append(item)
        return out


# ---------- basic photometric helpers ----------
def apply_exposure_gamma_temp(img_bgr, exposure_delta=0, gamma=1.0, kelvin_shift=0):
    img = img_bgr.astype(np.int16) + int(exposure_delta)
    img = np.clip(img, 0, 255).astype(np.uint8)

    if abs(gamma - 1.0) > 1e-3:
        tbl = np.clip((np.arange(256) / 255.0) ** (1.0 / gamma) * 255.0, 0, 255).astype(np.uint8)
        img = cv2.LUT(img, tbl)

    if kelvin_shift != 0:
        b, g, r = cv2.split(img)
        k = int(kelvin_shift)
        r = np.clip(r.astype(np.int16) + k, 0, 255).astype(np.uint8)
        b = np.clip(b.astype(np.int16) - k, 0, 255).astype(np.uint8)
        img = cv2.merge([b, g, r])

    return img


def add_vignette(img, strength=0.25):
    h, w = img.shape[:2]
    y = np.arange(h, dtype=np.float32)[:, None]
    x = np.arange(w, dtype=np.float32)[None, :]
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    r2 = ((x - cx) ** 2 + (y - cy) ** 2) / (cx * cx + cy * cy + 1e-9)
    mask = (1.0 - float(strength) * r2).clip(0.5, 1.0).astype(np.float32)
    out = (img.astype(np.float32) * mask[..., None]).clip(0, 255).astype(np.uint8)
    return out


# ---------- glare ----------
def _gaussian_spot(h, w, cx, cy, radius_px):
    y, x = np.ogrid[:h, :w]
    rr2 = float(max(8, int(radius_px))) ** 2
    g = np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / rr2)).astype(np.float32)
    return g


def add_lens_glare_opencv(
    img_bgr,
    u=0.75,
    v=0.20,
    severity=0.8,
    flicker_phase=0.0,
    bloom_radius_px=260,
    streak=True,
    ghosts=4,
    ghost_strength=0.55,
):
    sev = float(np.clip(severity, 0.0, 1.0))
    if sev <= 1e-6:
        return img_bgr

    h, w = img_bgr.shape[:2]
    cx = int(clamp(u, 0.0, 1.0) * (w - 1))
    cy = int(clamp(v, 0.0, 1.0) * (h - 1))

    flick = 1.0 + 0.35 * np.sin(flicker_phase) + 0.15 * np.sin(2.7 * flicker_phase)
    flick = float(np.clip(flick, 0.65, 1.6))

    out = img_bgr.astype(np.float32)

    bloom_r = int(bloom_radius_px * (0.7 + 0.6 * sev))
    spot = _gaussian_spot(h, w, cx, cy, bloom_r)
    bloom = (spot ** 0.85) * (255.0 * (0.35 + 1.10 * sev) * flick)

    out[..., 0] = np.clip(out[..., 0] + 0.55 * bloom, 0, 255)
    out[..., 1] = np.clip(out[..., 1] + 0.75 * bloom, 0, 255)
    out[..., 2] = np.clip(out[..., 2] + 1.00 * bloom, 0, 255)

    if streak:
        angle = -12.0 * np.pi / 180.0
        thickness = 1 + int(2 * sev)
        strength = (0.20 + 0.55 * sev) * flick
        overlay = out.copy()

        for k in range(-6, 7):
            off = int(k * (6 + 6 * sev))
            y0 = int(clamp(cy + off, 0, h - 1))
            y1 = int(clamp(cy + int(np.tan(angle) * (w - 1 - cx)) + off, 0, h - 1))
            cv2.line(overlay, (0, y0), (w - 1, y1), (255, 255, 255), thickness, cv2.LINE_AA)

        out = cv2.addWeighted(overlay, strength, out, 1.0 - strength, 0)

    if ghosts > 0:
        img_cx, img_cy = (w - 1) / 2.0, (h - 1) / 2.0
        vx, vy = (cx - img_cx), (cy - img_cy)
        gx0, gy0 = img_cx - vx, img_cy - vy

        overlay = out.copy()
        for i in range(ghosts):
            t = (i + 1) / float(ghosts + 1)
            gx = int(clamp(img_cx + (gx0 - img_cx) * t, 0, w - 1))
            gy = int(clamp(img_cy + (gy0 - img_cy) * t, 0, h - 1))

            r = int((35 + 90 * (1.0 - t)) * (0.4 + 0.9 * sev))
            alpha = ghost_strength * (0.25 + 0.75 * sev) * (0.6 + 0.4 * np.sin(flicker_phase + 3.0 * t))

            col = (int(180 + 60 * t), int(200 + 40 * t), 255)
            cv2.circle(overlay, (gx, gy), r, col, -1, cv2.LINE_AA)
            cv2.circle(overlay, (gx, gy), int(r * 0.55), (255, 255, 255), -1, cv2.LINE_AA)

            a = float(np.clip(alpha, 0.0, 0.9))
            out = cv2.addWeighted(overlay, a, out, 1.0 - a, 0)

    return out.astype(np.uint8)


# ---------- fog ----------
def add_fog_opencv(
    img_bgr: np.ndarray,
    severity: float = 0.5,
    fog_strength_rgb: float = 0.35,
    fog_whiteness: float = 0.88,
    horizon_rel: float = 0.60,
    gradient_power: float = 1.8,
    contrast_drop: float = 0.25,
    blur_px: int = 3,
    noise_std: float = 1.0,
):
    sev = float(np.clip(severity, 0.0, 1.0))
    base = float(np.clip(fog_strength_rgb, 0.0, 1.0))
    if sev <= 1e-6 or base <= 1e-6:
        return img_bgr

    h, w = img_bgr.shape[:2]
    img = img_bgr.astype(np.float32)

    fog_val = 255.0 * float(np.clip(fog_whiteness, 0.0, 1.0))
    fog_color = np.array([fog_val, fog_val, fog_val], dtype=np.float32)

    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    hz = float(np.clip(horizon_rel, 1e-3, 1.0))
    t = (hz - y) / hz
    t = np.clip(t, 0.0, 1.0)
    t = np.power(t, float(max(0.2, gradient_power)))

    alpha = (base * sev) * t
    alpha = np.clip(alpha, 0.0, 0.95).astype(np.float32)
    alpha = np.broadcast_to(alpha, (h, w)).astype(np.float32)
    alpha3 = alpha[..., None]

    cdrop = float(np.clip(contrast_drop, 0.0, 0.8))
    contrast = 1.0 - cdrop * sev
    img = (img - 128.0) * contrast + 128.0

    img = img * (1.0 - alpha3) + fog_color[None, None, :] * alpha3

    bp = int(blur_px)
    if bp > 0:
        k = bp
        if k % 2 == 0:
            k += 1
        k = max(3, min(51, k))
        img = cv2.GaussianBlur(img, (k, k), 0)

    ns = float(noise_std)
    if ns > 1e-6:
        n = np.random.normal(0.0, ns, size=img.shape).astype(np.float32)
        img = img + n

    return np.clip(img, 0, 255).astype(np.uint8)


# ---------- rain ----------
def add_rain_opencv(
    img_bgr: np.ndarray,
    now_s: float,
    severity: float = 0.7,
    density: float = 0.02,
    drop_length_px: int = 28,
    drop_thickness_px: int = 2,
    speed_px_per_s: float = 1200.0,
    wind_px_per_s: float = 160.0,
    blur_ksize: int = 3,
):
    sev = float(np.clip(severity, 0.0, 1.0))
    if sev <= 1e-6:
        return img_bgr

    h, w = img_bgr.shape[:2]

    den = float(max(0.0, density))
    den *= (0.15 + 1.85 * sev)

    L = int(max(6, min(120, int(drop_length_px))))
    T = int(max(1, min(6, int(drop_thickness_px))))

    speed = float(speed_px_per_s)
    wind = float(wind_px_per_s)

    n = int(w * h * den * 1e-4)
    n = int(clamp(n, 10, 9000))

    overlay = np.zeros((h, w, 3), dtype=np.uint8)

    dy = (now_s * speed) % float(h + L + 10)
    dx = (now_s * wind) % float(w + L + 10)

    base_val = int(120 + 90 * sev)
    base_val = int(clamp(base_val, 90, 255))

    slope = 0.0
    if abs(speed) > 1e-3:
        slope = wind / speed
    slope = float(np.clip(slope, -0.75, 0.75))

    rng = np.random.default_rng(int((now_s * 1000.0) % 2**32))

    for _ in range(n):
        x0 = int(rng.integers(0, w))
        y0 = int(rng.integers(0, h))
        x0 = int((x0 + dx) % w)
        y0 = int((y0 + dy) % h)

        l = int(L * (0.65 + 0.70 * float(rng.random())))
        x1 = int(x0 + slope * l)
        y1 = int(y0 + l)
        x1 = int(clamp(x1, 0, w - 1))
        y1 = int(clamp(y1, 0, h - 1))

        val = int(base_val * (0.65 + 0.45 * float(rng.random())))
        cv2.line(overlay, (x0, y0), (x1, y1), (val, val, val), T, cv2.LINE_AA)

    k = int(blur_ksize)
    if k > 0:
        if k % 2 == 0:
            k += 1
        k = int(clamp(k, 3, 11))
        overlay = cv2.GaussianBlur(overlay, (k, k), 0)

    alpha = float(np.clip(0.20 + 0.55 * sev, 0.0, 0.85))
    out = cv2.addWeighted(img_bgr, 1.0, overlay, alpha, 0.0)

    return out


# ---------- lens droplets (NEW) ----------
@dataclass
class Droplet:
    x: float
    y: float
    r: float
    vy: float
    vx: float
    wobble_phase: float
    life_s: float


def _draw_droplet_alpha(mask: np.ndarray, x: float, y: float, r: float, strength: float):
    """
    Adds a soft droplet alpha blob into mask (float32 0..1).
    """
    h, w = mask.shape
    r = float(max(2.0, r))
    x = float(x)
    y = float(y)

    x0 = int(max(0, np.floor(x - r - 3)))
    x1 = int(min(w - 1, np.ceil(x + r + 3)))
    y0 = int(max(0, np.floor(y - r - 3)))
    y1 = int(min(h - 1, np.ceil(y + r + 3)))
    if x1 <= x0 or y1 <= y0:
        return

    yy = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
    xx = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]

    # slightly oval droplet
    rx = r * 1.00
    ry = r * 1.25
    d2 = ((xx - x) / (rx + 1e-6)) ** 2 + ((yy - y) / (ry + 1e-6)) ** 2

    core = np.exp(-2.6 * d2)  # soft blob
    core *= float(np.clip(strength, 0.0, 1.0))
    sub = mask[y0:y1 + 1, x0:x1 + 1]
    sub[:] = np.clip(sub + core, 0.0, 1.0)


def add_lens_droplets(
    img_bgr: np.ndarray,
    droplets: list,
    dt: float,
    now_s: float,
    severity: float,
    spawn_rate_per_s: float,
    max_count: int,
    r_min: int,
    r_max: int,
    slide_speed_px_per_s: float,
    wobble_px_per_s: float,
    distort_strength: float,
    alpha: float,
    edge_dark: float,
):
    """
    Persistent lens droplets:
      - update droplet positions
      - spawn new droplets over time
      - create alpha mask
      - refract by displacement and add subtle highlight/dark rim
    """
    sev = float(np.clip(severity, 0.0, 1.0))
    if sev <= 1e-6:
        return img_bgr, droplets

    h, w = img_bgr.shape[:2]
    dt = float(max(0.0, dt))

    # update existing droplets
    keep = []
    for d in droplets:
        d.life_s -= dt
        if d.life_s <= 0.0:
            continue

        # slide down
        d.y += d.vy * dt

        # wobble sideways
        wob = float(np.sin(d.wobble_phase + now_s * 2.7)) * float(wobble_px_per_s) * dt
        d.x += d.vx * dt + wob

        # mild shrink over time
        d.r *= (1.0 - 0.05 * dt)

        if d.r < 2.0:
            continue
        if d.y > h + 2.0 * d.r:
            continue

        # wrap or clamp X
        if d.x < -2.0 * d.r:
            d.x += w + 4.0 * d.r
        elif d.x > w + 2.0 * d.r:
            d.x -= w + 4.0 * d.r

        keep.append(d)

    droplets = keep

    # spawn new droplets
    max_count = int(clamp(int(max_count), 0, 500))
    if max_count > 0 and len(droplets) < max_count:
        rate = float(max(0.0, spawn_rate_per_s)) * (0.20 + 1.80 * sev)
        expected = rate * dt
        n_new = int(np.floor(expected))
        if random.random() < (expected - n_new):
            n_new += 1

        # cap to available slots
        n_new = int(min(n_new, max_count - len(droplets)))
        if n_new > 0:
            rmin_i = int(clamp(int(r_min), 2, 200))
            rmax_i = int(clamp(int(r_max), rmin_i, 260))
            for _ in range(n_new):
                rr = float(random.randint(rmin_i, rmax_i))
                x = float(random.uniform(0.0, w - 1.0))
                y = float(random.uniform(-0.20 * h, 0.05 * h))  # impacts near top often
                vy = float(slide_speed_px_per_s) * (0.55 + 0.75 * random.random())
                vx = float(random.uniform(-0.25, 0.25)) * float(wobble_px_per_s)
                life = float(random.uniform(2.5, 8.0)) * (0.70 + 0.60 * sev)
                droplets.append(
                    Droplet(
                        x=x,
                        y=y,
                        r=rr,
                        vy=vy,
                        vx=vx,
                        wobble_phase=random.uniform(0, 6.28),
                        life_s=life,
                    )
                )

    if not droplets:
        return img_bgr, droplets

    # build alpha mask
    mask = np.zeros((h, w), dtype=np.float32)
    strength_base = float(np.clip(alpha, 0.0, 1.0)) * (0.25 + 0.75 * sev)
    for d in droplets:
        _draw_droplet_alpha(mask, d.x, d.y, d.r, strength=strength_base)

    # smooth mask for nicer edges
    mask = cv2.GaussianBlur(mask, (0, 0), 2.0)

    # compute displacement from mask gradient
    gx = cv2.Sobel(mask, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(mask, cv2.CV_32F, 0, 1, ksize=3)

    # scale distortion
    ds = float(np.clip(distort_strength, 0.0, 60.0)) * (0.20 + 0.80 * sev)
    disp_x = -gx * ds
    disp_y = -gy * ds

    # base coordinate grid
    xs = np.tile(np.arange(w, dtype=np.float32)[None, :], (h, 1))
    ys = np.tile(np.arange(h, dtype=np.float32)[:, None], (1, w))

    map_x = xs + disp_x
    map_y = ys + disp_y

    refr = cv2.remap(
        img_bgr, map_x, map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT
    )

    # edge cues
    edge = cv2.Laplacian(mask, cv2.CV_32F, ksize=3)
    edge = np.clip(edge, -1.0, 1.0)

    highlight = np.clip(edge, 0.0, 1.0)
    rim = np.clip(-edge, 0.0, 1.0)

    highlight = cv2.GaussianBlur(highlight, (0, 0), 1.2)
    rim = cv2.GaussianBlur(rim, (0, 0), 1.2)

    out = img_bgr.astype(np.float32)
    refr_f = refr.astype(np.float32)

    a = np.clip(mask * (0.45 + 0.55 * sev), 0.0, 1.0)[..., None]
    out = out * (1.0 - a) + refr_f * a

    hl = (highlight * (18.0 + 30.0 * sev))[:, :, None]
    rd = (rim * (float(np.clip(edge_dark, 0.0, 1.0)) * (20.0 + 55.0 * sev)))[:, :, None]
    out = np.clip(out + hl - rd, 0, 255)

    return out.astype(np.uint8), droplets


class CompressedRGBInjector:
    def __init__(self):
        # topics
        self.in_topic = rospy.get_param("~in_topic", "/center_camera/image_color/compressed")
        self.out_topic = rospy.get_param("~out_topic", "/center_camera/image_color_ai/compressed")

        # common knobs
        self.severity = float(np.clip(float(rospy.get_param("~severity", 0.0)), 0.0, 1.0))
        self.latency_s = float(rospy.get_param("~latency_s", 0.0))
        self.drop_prob = float(rospy.get_param("~drop_prob", 0.0))
        self.jpeg_quality = int(rospy.get_param("~jpeg_quality", 85))

        # enable flags
        self.enable_exposure_gamma_temp = bool(rospy.get_param("~enable_exposure_gamma_temp", False))
        self.enable_vignette = bool(rospy.get_param("~enable_vignette", False))
        self.enable_glare = bool(rospy.get_param("~enable_glare", False))

        # rain
        self.enable_rain = bool(rospy.get_param("~enable_rain", False))
        self.rain_density = float(rospy.get_param("~rain_density", 0.02))
        self.rain_drop_length_px = int(rospy.get_param("~rain_drop_length_px", 28))
        self.rain_drop_thickness_px = int(rospy.get_param("~rain_drop_thickness_px", 2))
        self.rain_speed_px_per_s = float(rospy.get_param("~rain_speed_px_per_s", 1200.0))
        self.rain_wind_px_per_s = float(rospy.get_param("~rain_wind_px_per_s", 160.0))
        self.rain_blur_ksize = int(rospy.get_param("~rain_blur_ksize", 3))

        # lens droplets (NEW)
        self.enable_lens_droplets = bool(rospy.get_param("~enable_lens_droplets", False))
        self.droplet_spawn_rate_per_s = float(rospy.get_param("~droplet_spawn_rate_per_s", 12.0))
        self.droplet_max_count = int(rospy.get_param("~droplet_max_count", 60))
        self.droplet_radius_px_min = int(rospy.get_param("~droplet_radius_px_min", 6))
        self.droplet_radius_px_max = int(rospy.get_param("~droplet_radius_px_max", 22))
        self.droplet_slide_speed_px_per_s = float(rospy.get_param("~droplet_slide_speed_px_per_s", 260.0))
        self.droplet_wobble_px_per_s = float(rospy.get_param("~droplet_wobble_px_per_s", 45.0))
        self.droplet_distort_strength = float(rospy.get_param("~droplet_distort_strength", 14.0))
        self.droplet_alpha = float(rospy.get_param("~droplet_alpha", 0.22))
        self.droplet_edge_dark = float(rospy.get_param("~droplet_edge_dark", 0.25))

        # fog + jpeg degrade
        self.enable_fog = bool(rospy.get_param("~enable_fog", False))
        self.fog_strength_rgb = float(rospy.get_param("~fog_strength_rgb", 0.35))
        self.fog_whiteness = float(rospy.get_param("~fog_whiteness", 0.88))
        self.fog_horizon_rel = float(rospy.get_param("~fog_horizon_rel", 0.60))
        self.fog_gradient_power = float(rospy.get_param("~fog_gradient_power", 1.8))
        self.fog_contrast_drop = float(rospy.get_param("~fog_contrast_drop", 0.25))
        self.fog_blur_px = int(rospy.get_param("~fog_blur_px", 3))
        self.fog_noise_std = float(rospy.get_param("~fog_noise_std", 1.0))

        self.enable_jpeg_degrade = bool(rospy.get_param("~enable_jpeg_degrade", False))
        self.jpeg_degrade_quality = int(rospy.get_param("~jpeg_degrade_quality", 35))

        # fixed environment labels
        self.fixed_day_mode = str(rospy.get_param("~fixed_day_mode", "sunny")).strip().lower()
        self.fixed_weather = str(rospy.get_param("~fixed_weather", "clear")).strip().lower()

        self.day_lut = {
            "sunny": dict(exp=+12, gamma=0.95, kelvin=+10, glare=0.95),
            "cloudy": dict(exp=-8, gamma=1.05, kelvin=-6, glare=0.35),
            "overcast": dict(exp=-16, gamma=1.10, kelvin=-10, glare=0.15),
        }
        self.weather_modes = ["clear", "rain", "snow", "fog"]
        if self.fixed_day_mode not in self.day_lut:
            self.fixed_day_mode = "sunny"
        if self.fixed_weather not in self.weather_modes:
            self.fixed_weather = "clear"

        # glare params
        self.glare_u = float(rospy.get_param("~glare_u", 0.75))
        self.glare_v = float(rospy.get_param("~glare_v", 0.20))
        self.glare_bloom_radius = int(rospy.get_param("~glare_bloom_radius", 320))
        self.glare_ghosts = int(rospy.get_param("~glare_ghosts", 5))
        self.glare_ghost_strength = float(rospy.get_param("~glare_ghost_strength", 0.65))
        self.glare_streak = bool(rospy.get_param("~glare_streak", True))
        self.glare_flicker_hz = float(rospy.get_param("~glare_flicker_hz", 6.5))

        # time state
        self._last_t = rospy.Time.now().to_sec()
        self._phase_glare = 0.0

        # droplet state
        self._droplets = []

        # ROS I/O
        self.delay_q = DelayQ(maxlen=256, secs=self.latency_s)
        self.pub = rospy.Publisher(self.out_topic, CompressedImage, queue_size=2)
        self.sub = rospy.Subscriber(self.in_topic, CompressedImage, self.cb, queue_size=2, buff_size=2**24)
        self.timer = rospy.Timer(rospy.Duration(0.01), self.pump)

        self._in_count = 0
        self._out_count = 0
        self._last_report = rospy.Time.now().to_sec()

        rospy.loginfo("CompressedRGBInjector running")
        rospy.loginfo("  in_topic=%s", self.in_topic)
        rospy.loginfo("  out_topic=%s", self.out_topic)
        rospy.loginfo("  severity=%.3f jpeg_quality=%d", self.severity, self.jpeg_quality)
        rospy.loginfo("  day=%s weather=%s", self.fixed_day_mode, self.fixed_weather)
        rospy.loginfo("  rain: enable=%s density=%.4f", str(self.enable_rain), float(self.rain_density))
        rospy.loginfo(
            "  lens_droplets: enable=%s rate=%.2f max=%d",
            str(self.enable_lens_droplets),
            float(self.droplet_spawn_rate_per_s),
            int(self.droplet_max_count),
        )
        rospy.loginfo("  fog: enable=%s strength=%.3f", str(self.enable_fog), float(self.fog_strength_rgb))

    def decode_jpeg(self, msg: CompressedImage):
        if not msg.data:
            return None
        arr = np.frombuffer(msg.data, np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def _encode_jpeg_quality(self, bgr: np.ndarray, quality: int):
        q = int(clamp(int(quality), 5, 100))
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if not ok:
            return None
        return enc.tobytes()

    def encode_jpeg(self, bgr: np.ndarray):
        return self._encode_jpeg_quality(bgr, self.jpeg_quality)

    def apply_effects(self, bgr: np.ndarray, now_s: float):
        sev = float(np.clip(self.severity, 0.0, 1.0))
        if sev <= 1e-6:
            return bgr

        dt = max(0.0, now_s - self._last_t)
        self._last_t = now_s
        self._phase_glare += 2.0 * np.pi * float(self.glare_flicker_hz) * dt

        day = self.day_lut[self.fixed_day_mode]
        out = bgr

        if self.enable_exposure_gamma_temp:
            exp = int(round(day["exp"] * sev))
            gamma = 1.0 + (day["gamma"] - 1.0) * sev
            kelvin = int(round(day["kelvin"] * sev))
            out = apply_exposure_gamma_temp(out, exposure_delta=exp, gamma=gamma, kelvin_shift=kelvin)

        if self.enable_vignette:
            out = add_vignette(out, strength=0.20 * sev)

        if self.enable_fog or (self.fixed_weather == "fog"):
            out = add_fog_opencv(
                out,
                severity=sev,
                fog_strength_rgb=self.fog_strength_rgb,
                fog_whiteness=self.fog_whiteness,
                horizon_rel=self.fog_horizon_rel,
                gradient_power=self.fog_gradient_power,
                contrast_drop=self.fog_contrast_drop,
                blur_px=self.fog_blur_px,
                noise_std=self.fog_noise_std,
            )

        # rain streaks
        if self.enable_rain or (self.fixed_weather == "rain"):
            out = add_rain_opencv(
                out,
                now_s=now_s,
                severity=sev,
                density=self.rain_density,
                drop_length_px=self.rain_drop_length_px,
                drop_thickness_px=self.rain_drop_thickness_px,
                speed_px_per_s=self.rain_speed_px_per_s,
                wind_px_per_s=self.rain_wind_px_per_s,
                blur_ksize=self.rain_blur_ksize,
            )

        # lens droplets: apply after rain so droplets refract the rainy image
        if self.enable_lens_droplets or (self.fixed_weather == "rain"):
            out, self._droplets = add_lens_droplets(
                out,
                droplets=self._droplets,
                dt=dt,
                now_s=now_s,
                severity=sev,
                spawn_rate_per_s=self.droplet_spawn_rate_per_s,
                max_count=self.droplet_max_count,
                r_min=self.droplet_radius_px_min,
                r_max=self.droplet_radius_px_max,
                slide_speed_px_per_s=self.droplet_slide_speed_px_per_s,
                wobble_px_per_s=self.droplet_wobble_px_per_s,
                distort_strength=self.droplet_distort_strength,
                alpha=self.droplet_alpha,
                edge_dark=self.droplet_edge_dark,
            )

        if self.enable_glare:
            glare_strength = float(np.clip(day["glare"] * sev, 0.0, 1.0))
            out = add_lens_glare_opencv(
                out,
                u=self.glare_u,
                v=self.glare_v,
                severity=glare_strength,
                flicker_phase=self._phase_glare,
                bloom_radius_px=self.glare_bloom_radius,
                streak=self.glare_streak,
                ghosts=self.glare_ghosts,
                ghost_strength=self.glare_ghost_strength,
            )

        return out

    def cb(self, msg: CompressedImage):
        self._in_count += 1

        if random.random() < self.drop_prob:
            return

        bgr = self.decode_jpeg(msg)
        if bgr is None:
            rospy.logwarn_throttle(2.0, "decode_jpeg failed (format=%s len=%d)", str(msg.format), len(msg.data))
            return

        now_s = rospy.Time.now().to_sec()
        try:
            bgr2 = self.apply_effects(bgr, now_s)
        except Exception as e:
            rospy.logerr_throttle(2.0, "apply_effects exception: %s", str(e))
            return

        if self.enable_jpeg_degrade:
            data = self._encode_jpeg_quality(bgr2, self.jpeg_degrade_quality)
        else:
            data = self.encode_jpeg(bgr2)

        if data is None:
            rospy.logwarn_throttle(2.0, "encode_jpeg failed")
            return

        out = CompressedImage()
        out.header = msg.header
        out.header.stamp = rospy.Time.now()
        out.format = msg.format if msg.format else "jpeg"
        out.data = data

        self.delay_q.set_delay(self.latency_s)
        self.delay_q.push(out)

        now = rospy.Time.now().to_sec()
        if now - self._last_report > 2.0:
            self._last_report = now
            rospy.loginfo("frames in=%d out=%d -> %s", self._in_count, self._out_count, self.out_topic)

    def pump(self, _evt):
        for m in self.delay_q.pop_ready():
            self.pub.publish(m)
            self._out_count += 1


if __name__ == "__main__":
    rospy.init_node("camera_fault_injector_compressed", anonymous=False)
    CompressedRGBInjector()
    rospy.spin()
