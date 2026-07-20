"""Ultralytics YOLO adapter — works for YOLO11, YOLO26, and other .pt families."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from paired.adapters.proposal_base import ProposalBranchAdapter
from paired.schemas.proposal import BBox, ProposalBranchOutput, ProposalRecord, SCHEMA_VERSION as PROP_VER


class YOLOUltralyticsAdapter(ProposalBranchAdapter):
    def __init__(
        self,
        branch_impl: str,
        weights_path: str,
        *,
        conf: float = 0.25,
        iou: float = 0.45,
        imgsz: int = 640,
        device: str = "cuda",
    ):
        from ultralytics import YOLO

        self.branch_impl = branch_impl
        self._conf = conf
        self._iou = iou
        self._imgsz = imgsz
        dev = 0 if device == "cuda" else "cpu"
        self._device = dev
        self._model = YOLO(weights_path)
        self._names = getattr(self._model, "names", None) or {}

    def get_default_branch_meta(self) -> Dict[str, Any]:
        return {
            "ultralytics": True,
            "conf": self._conf,
            "iou": self._iou,
            "imgsz": self._imgsz,
        }

    def predict_frame(
        self,
        bgr: np.ndarray,
        *,
        frame_id: str,
        bag_id: str,
        timestamp_sec: float,
        source_frame_path: str,
        **kwargs: Any,
    ) -> ProposalBranchOutput:
        h, w = bgr.shape[:2]
        res = self._model.predict(
            source=bgr,
            conf=self._conf,
            iou=self._iou,
            imgsz=self._imgsz,
            device=self._device,
            verbose=False,
        )
        r = res[0]
        proposals: list = []
        if r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy().astype(int)
            for i in range(len(xyxy)):
                cid = int(clss[i])
                if isinstance(self._names, dict):
                    cname = self._names.get(cid, str(cid))
                elif isinstance(self._names, (list, tuple)) and 0 <= cid < len(self._names):
                    cname = str(self._names[cid])
                else:
                    cname = str(cid)
                proposals.append(
                    ProposalRecord(
                        proposal_index=i,
                        bbox=BBox(
                            xyxy=(float(xyxy[i, 0]), float(xyxy[i, 1]), float(xyxy[i, 2]), float(xyxy[i, 3])),
                            score=float(confs[i]),
                            class_id=cid,
                            class_name=str(cname),
                            logits=None,
                            track_id=None,
                            prev_frame_ref=None,
                        ),
                        meta={},
                    )
                )

        return ProposalBranchOutput(
            schema_version=PROP_VER,
            branch_impl=self.branch_impl,
            frame_id=frame_id,
            bag_id=bag_id,
            timestamp_sec=float(timestamp_sec),
            image_width=int(w),
            image_height=int(h),
            source_frame_path=source_frame_path,
            proposals=proposals,
            branch_meta=self.get_default_branch_meta(),
        )
