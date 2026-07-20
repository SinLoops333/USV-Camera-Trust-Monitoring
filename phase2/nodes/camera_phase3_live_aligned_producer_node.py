#!/usr/bin/env python3
"""
Live Phase 3 aligned-record producer: camera image -> Grounding DINO + Mask2Former (paired_stack)
-> ProposalContextPair JSON on disk -> std_msgs/String path for camera_phase3_reliability_node.

Reuses offline Phase 3 adapters and compute_proposal_aligned_context; does not retrain or change
schemas. Heavy inference: use ~max_rate_hz to limit load.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np
import rospy
import yaml
from cv_bridge import CvBridge
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String


def _default_phase3_root() -> str:
    env = os.environ.get("CAMERA_PHASE3_RESTART", "").strip()
    if env:
        return os.path.abspath(env)
    try:
        import rospkg

        pkg_path = rospkg.RosPack().get_path("4WD_description")
        return os.path.join(pkg_path, "src", "camera", "camera_phase3_restart")
    except Exception:
        here = os.path.dirname(os.path.abspath(__file__))
        return os.path.normpath(os.path.join(here, "..", "camera_phase3_restart"))


def _resolve(root: str, rel_or_abs: str) -> str:
    rel_or_abs = rel_or_abs.strip()
    if not rel_or_abs:
        return ""
    return rel_or_abs if os.path.isabs(rel_or_abs) else os.path.normpath(os.path.join(root, rel_or_abs))


class CameraPhase3LiveAlignedProducerNode:
    def __init__(self) -> None:
        self._bridge = CvBridge()
        self._root = os.path.abspath(str(rospy.get_param("~phase3_project_root", _default_phase3_root())))
        _ensure_phase3_path(self._root)

        stack_rel = str(rospy.get_param("~paired_stack_yaml", "configs/paired_stack.yaml"))
        self._stack_path = _resolve(self._root, stack_rel)
        if not os.path.isfile(self._stack_path):
            rospy.logfatal("[phase3_live] paired_stack not found: %s", self._stack_path)
            raise SystemExit(1)

        with open(self._stack_path, "r", encoding="utf-8") as f:
            self._stack: Dict[str, Any] = yaml.safe_load(f)

        bench_rel = self._stack.get("benchmark_config", "configs/benchmark.yaml")
        self._bench_path_resolved = _resolve(self._root, bench_rel)
        if not os.path.isfile(self._bench_path_resolved):
            rospy.logfatal("[phase3_live] benchmark yaml not found: %s", self._bench_path_resolved)
            raise SystemExit(1)

        runtime_subdir = str(rospy.get_param("~runtime_subdir", "outputs/ros_live_runtime"))
        self._runtime_root = _resolve(self._root, runtime_subdir)
        self._mask_dir = os.path.join(self._runtime_root, "masks")
        self._aligned_dir = os.path.join(self._runtime_root, "aligned")
        os.makedirs(self._mask_dir, exist_ok=True)
        os.makedirs(self._aligned_dir, exist_ok=True)

        self._dev_override = str(rospy.get_param("~inference_device", "")).strip()
        self._bench_path_effective = self._bench_path_resolved
        if self._dev_override:
            with open(self._bench_path_resolved, "r", encoding="utf-8") as f:
                bench_doc = yaml.safe_load(f)
            bench_doc["device"] = self._dev_override
            bench_effective = os.path.join(self._runtime_root, "_benchmark_device_override.yaml")
            with open(bench_effective, "w", encoding="utf-8") as f:
                yaml.safe_dump(bench_doc, f, sort_keys=False)
            self._bench_path_effective = bench_effective

        align = self._stack.get("alignment") or {}
        self._expand_ratio = float(align.get("expand_ratio", 1.35))
        self._save_patches = bool(rospy.get_param("~save_context_patches", False))
        self._patch_dir: Optional[str] = None
        if self._save_patches:
            self._patch_dir = os.path.join(self._aligned_dir, "context_patches")
            os.makedirs(self._patch_dir, exist_ok=True)

        self._proposal = None  # lazy: Grounding DINO + Mask2Former load on first frame
        self._context = None
        self._adapter_init_lock = threading.Lock()

        self._bag_id = str(rospy.get_param("~live_bag_id", "live"))
        self._max_rate_hz = float(rospy.get_param("~max_rate_hz", 0.2))
        self._last_proc_wall: float = 0.0
        self._proposal_policy = str(rospy.get_param("~proposal_policy", "best")).strip().lower()
        if self._proposal_policy not in ("best", "all"):
            rospy.logwarn("[phase3_live] invalid proposal_policy %r; using best", self._proposal_policy)
            self._proposal_policy = "best"

        out_topic = str(rospy.get_param("~aligned_record_path_topic", "/camera/phase3/aligned_record_path"))
        self._pub = rospy.Publisher(out_topic, String, queue_size=2, latch=False)

        transport = str(rospy.get_param("~image_transport", "compressed")).strip().lower()
        if transport == "compressed":
            topic = str(rospy.get_param("~image_topic", "/center_camera/image_color/compressed"))
            rospy.Subscriber(topic, CompressedImage, self._on_compressed, queue_size=1, buff_size=2**24)
            rospy.loginfo("[phase3_live] subscribing CompressedImage: %s", topic)
        elif transport == "raw":
            topic = str(rospy.get_param("~image_topic", "/center_camera/image_color"))
            rospy.Subscriber(topic, Image, self._on_raw, queue_size=1, buff_size=2**24)
            rospy.loginfo("[phase3_live] subscribing Image (raw): %s", topic)
        else:
            rospy.logfatal("[phase3_live] image_transport must be compressed or raw")
            raise SystemExit(1)

        self._lock = threading.Lock()
        self._seq = 0

        rospy.loginfo("[phase3_live] phase3_project_root=%s", self._root)
        rospy.loginfo("[phase3_live] paired_stack=%s", self._stack_path)
        rospy.loginfo(
            "[phase3_live] stack proposal=%s context=%s (models load on first frame)",
            self._stack.get("proposal_branch", {}).get("impl"),
            self._stack.get("context_branch", {}).get("impl"),
        )
        rospy.loginfo("[phase3_live] runtime_root=%s expand_ratio=%.3f", self._runtime_root, self._expand_ratio)
        rospy.loginfo("[phase3_live] publish topic=%s policy=%s max_rate_hz=%.3f", out_topic, self._proposal_policy, self._max_rate_hz)

    def _ensure_adapters(self) -> None:
        if self._proposal is not None:
            return
        with self._adapter_init_lock:
            if self._proposal is not None:
                return
            rospy.loginfo("[phase3_live] loading proposal/context models (one-time, may take a while)...")
            from paired.adapters.context_factory import load_benchmark_device, load_context_adapter  # noqa: E402
            from paired.adapters.proposal_factory import load_proposal_adapter  # noqa: E402

            prop_device = self._dev_override or load_benchmark_device(self._bench_path_effective)
            self._proposal = load_proposal_adapter(self._stack["proposal_branch"], self._root, prop_device)
            self._context = load_context_adapter(self._stack["context_branch"], self._bench_path_effective)
            rospy.loginfo(
                "[phase3_live] models ready: proposal=%s context=%s",
                self._proposal.branch_impl,
                self._context.branch_impl,
            )

    def _throttle(self) -> bool:
        if self._max_rate_hz <= 0.0:
            return False
        min_dt = 1.0 / self._max_rate_hz
        now = time.time()
        if now - self._last_proc_wall < min_dt:
            return True
        self._last_proc_wall = now
        return False

    def _on_compressed(self, msg: CompressedImage) -> None:
        try:
            bgr = self._bridge.compressed_imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:  # noqa: BLE001
            rospy.logwarn_throttle(5.0, "[phase3_live] compressed decode failed: %s", exc)
            return
        self._process_bgr(bgr, float(msg.header.stamp.to_sec()) if msg.header.stamp else rospy.Time.now().to_sec())

    def _on_raw(self, msg: Image) -> None:
        try:
            bgr = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as exc:  # noqa: BLE001
            rospy.logwarn_throttle(5.0, "[phase3_live] raw decode failed: %s", exc)
            return
        self._process_bgr(bgr, float(msg.header.stamp.to_sec()) if msg.header.stamp else rospy.Time.now().to_sec())

    def _process_bgr(self, bgr: np.ndarray, stamp_sec: float) -> None:
        if self._throttle():
            return
        if not self._lock.acquire(blocking=False):
            return
        try:
            self._ensure_adapters()
            self._seq += 1
            fid = f"live_{stamp_sec:.6f}_{self._seq:06d}"
            src_path = "ros_live"

            from paired.alignment.proposal_context import compute_proposal_aligned_context  # noqa: E402
            from paired.schemas.fusion import ProposalContextPair  # noqa: E402

            t0 = time.time()
            assert self._context is not None and self._proposal is not None
            cdat = self._context.predict_frame(
                bgr,
                frame_id=fid,
                bag_id=self._bag_id,
                timestamp_sec=stamp_sec,
                source_frame_path=src_path,
                mask_dir=self._mask_dir,
            )
            water = self._context.load_water_binary_mask(cdat)
            pdat = self._proposal.predict_frame(
                bgr,
                frame_id=fid,
                bag_id=self._bag_id,
                timestamp_sec=stamp_sec,
                source_frame_path=src_path,
            )
            infer_s = time.time() - t0
            if not pdat.proposals:
                rospy.logwarn_throttle(10.0, "[phase3_live] no proposals for frame %s (infer %.2fs)", fid, infer_s)
                return

            props = list(pdat.proposals)
            if self._proposal_policy == "best":
                props = sorted(props, key=lambda pr: pr.bbox.score, reverse=True)[:1]

            for pr in props:
                aligned = compute_proposal_aligned_context(
                    water,
                    pr.bbox,
                    expand_ratio=self._expand_ratio,
                    patch_dir=self._patch_dir,
                    frame_id=fid,
                    proposal_index=pr.proposal_index,
                )
                cleanup_stats = (pdat.branch_meta or {}).get("dino_proposal_cleanup_stats")
                pair = ProposalContextPair(
                    frame_id=fid,
                    proposal_index=pr.proposal_index,
                    bbox=pr.bbox,
                    context=cdat,
                    aligned=aligned,
                    pair_meta={
                        "live_ros_producer": True,
                        "proposal_branch": pdat.branch_impl,
                        "context_branch": cdat.branch_impl,
                        "dino_proposal_cleanup_stats": cleanup_stats,
                    },
                )
                rec_path = os.path.join(self._aligned_dir, f"{fid}_p{pr.proposal_index:03d}.json")
                with open(rec_path, "w", encoding="utf-8") as rf:
                    json.dump(pair.to_dict(), rf, indent=2)
                self._pub.publish(String(rec_path))
                rospy.loginfo(
                    "[phase3_live] published %s (infer %.2fs, score=%.3f)",
                    rec_path,
                    infer_s,
                    pr.bbox.score,
                )
        except Exception as exc:  # noqa: BLE001
            rospy.logerr("[phase3_live] pipeline failed: %s", exc)
        finally:
            self._lock.release()


def _ensure_phase3_path(root: str) -> None:
    if root not in sys.path:
        sys.path.insert(0, root)


def main() -> None:
    rospy.init_node("camera_phase3_live_aligned_producer_node", anonymous=False)
    CameraPhase3LiveAlignedProducerNode()
    rospy.spin()


if __name__ == "__main__":
    main()
