"""Small helpers shared by per-track infer.py scripts."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple


def load_yaml(path: str) -> Dict[str, Any]:
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_project_paths(cfg: Dict[str, Any]) -> str:
    root = str(cfg.get("project_root", "")).rstrip("/")
    return root


def iter_manifest(
    root: str, manifest_rel: str, max_frames: int
) -> Generator[Dict[str, Any], None, None]:
    mp = manifest_rel if os.path.isabs(manifest_rel) else os.path.join(root, manifest_rel)
    n = 0
    with open(mp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("error"):
                continue
            yield rec
            n += 1
            if max_frames > 0 and n >= max_frames:
                break


def _temporal_numeric_summary(values: List[float], name: str) -> Dict[str, Any]:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    mean = sum(s) / n
    var = sum((x - mean) ** 2 for x in s) / max(1, (n - 1))
    return {
        f"{name}_mean": mean,
        f"{name}_std": var ** 0.5,
        f"{name}_min": s[0],
        f"{name}_max": s[-1],
        f"{name}_p50": s[n // 2],
    }


def _summarize_per_frame_meta(metas: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    wa = [float(m["water_area_frac"]) for m in metas if "water_area_frac" in m and "error" not in m]
    if wa:
        out["water_area_frac_temporal"] = _temporal_numeric_summary(wa, "water_area_frac")
    nd = [float(m["num_detections"]) for m in metas if "num_detections" in m]
    if nd:
        out["num_detections_temporal"] = _temporal_numeric_summary(nd, "num_detections")
    nc = [float(m["num_classes_in_frame"]) for m in metas if "num_classes_in_frame" in m]
    if nc:
        out["num_classes_in_frame_temporal"] = _temporal_numeric_summary(nc, "num_classes_in_frame")
    errs = [m for m in metas if m.get("error")]
    if errs:
        out["frames_with_meta_errors"] = len(errs)
        out["sample_meta_errors"] = errs[:5]
    return out


@dataclass
class Stats:
    times_ms: List[float] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def add_ms(self, dt: float) -> None:
        self.times_ms.append(dt * 1000.0)

    def summary(self) -> Dict[str, Any]:
        if not self.times_ms:
            return {"frames": 0, "error": "no successful frames"}
        t = sorted(self.times_ms)
        n = len(t)
        return {
            "frames": n,
            "latency_ms_mean": sum(t) / n,
            "latency_ms_p50": t[n // 2],
            "latency_ms_p95": t[int(n * 0.95) - 1] if n >= 2 else t[0],
            "fps_approx": 1000.0 / (sum(t) / n) if t else 0.0,
            **self.extra,
        }


def write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def run_loop(
    root: str,
    cfg: Dict[str, Any],
    track: str,
    on_frame: Callable[[str, str], Tuple[Optional[Any], Dict[str, Any]]],
) -> Dict[str, Any]:
    manifest = str(cfg["manifest"])
    max_frames = int(cfg.get("max_frames", 0))
    out_root = cfg.get("outputs_root", "outputs")
    out_dir = out_root if os.path.isabs(out_root) else os.path.join(root, out_root, track)
    os.makedirs(out_dir, exist_ok=True)
    overlay_dir = os.path.join(out_dir, "overlays")
    os.makedirs(overlay_dir, exist_ok=True)

    try:
        import torch

        if cfg.get("device") == "cuda" and torch.cuda.is_available() and cfg.get("log_cuda_peak_mib", True):
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    stats = Stats()
    failures = 0
    cap = int(cfg.get("per_frame_meta_cap", 0))
    all_meta: List[Dict[str, Any]] = []

    for i, rec in enumerate(iter_manifest(root, manifest, max_frames)):
        fpath = rec["frame_path"]
        abs_path = fpath if os.path.isabs(fpath) else os.path.join(root, fpath)
        t0 = time.perf_counter()
        try:
            vis, meta = on_frame(abs_path, rec["bag"])
        except Exception as e:
            failures += 1
            stats.extra.setdefault("errors", []).append({"frame": abs_path, "err": str(e)})
            continue
        dt = time.perf_counter() - t0
        stats.add_ms(dt)
        if meta:
            all_meta.append(meta)
            lst = stats.extra.setdefault("per_frame_meta", [])
            if cap <= 0 or len(lst) < cap:
                lst.append(meta)
        if vis is not None:
            import cv2

            oname = f"{rec['bag']}_{rec.get('seq_in_bag_extract', i):06d}.png"
            cv2.imwrite(os.path.join(overlay_dir, oname), vis)

    summ = stats.summary()
    summ["failures"] = failures
    summ["track"] = track
    if all_meta:
        summ["temporal_summary"] = _summarize_per_frame_meta(all_meta)

    try:
        import torch

        if cfg.get("device") == "cuda" and torch.cuda.is_available() and cfg.get("log_cuda_peak_mib", True):
            summ["cuda_peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    except Exception:
        pass

    write_json(os.path.join(out_dir, "metrics.json"), summ)
    return summ
