"""Hugging Face Grounding DINO as a first-class ProposalBranchAdapter (primary proposal branch)."""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from paired.adapters.dino_proposal_cleanup import DinoProposalCleanupConfig, apply_dino_proposal_cleanup
from paired.adapters.proposal_base import ProposalBranchAdapter
from paired.schemas.proposal import BBox, ProposalBranchOutput, ProposalRecord, SCHEMA_VERSION as PROP_VER


def _label_to_class_id(label: str) -> int:
    h = hashlib.md5(label.encode("utf-8")).hexdigest()
    return int(h[:8], 16) % 900_000 + 100_000


class GroundingDinoHFAdapter(ProposalBranchAdapter):
    """Same JSON contract as YOLOUltralyticsAdapter; `branch_impl` defaults to `grounding_dino`."""

    def __init__(
        self,
        branch_impl: str = "grounding_dino",
        *,
        model_id: str,
        text_prompt: str,
        device: str = "cuda",
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        max_proposals_per_frame: int = 50,
        proposal_cleanup: Optional[Dict[str, Any]] = None,
    ):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.branch_impl = branch_impl
        self._model_id = model_id
        self._text_prompt = text_prompt.strip()
        self._device = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
        self._box_threshold = float(box_threshold)
        self._text_threshold = float(text_threshold)
        self._max_prop = int(max_proposals_per_frame)
        self._cleanup_cfg = DinoProposalCleanupConfig.from_mapping(proposal_cleanup)

        self._processor = AutoProcessor.from_pretrained(model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        self._model.to(self._device)
        self._model.eval()

    def get_default_branch_meta(self) -> Dict[str, Any]:
        return {
            "hf_model_id": self._model_id,
            "box_threshold": self._box_threshold,
            "text_threshold": self._text_threshold,
            "text_prompt": self._text_prompt,
            "max_proposals_per_frame": self._max_prop,
            "backend": "transformers.GroundingDinoForObjectDetection",
            "proposal_cleanup": {
                "enabled": self._cleanup_cfg.enabled,
                "require_same_class": self._cleanup_cfg.require_same_class,
                "contain_min_ratio": self._cleanup_cfg.contain_min_ratio,
                "duplicate_iou_min": self._cleanup_cfg.duplicate_iou_min,
                "contain_min_area_px": self._cleanup_cfg.contain_min_area_px,
            },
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
        rgb = bgr[:, :, ::-1]
        image = Image.fromarray(rgb)

        inputs = self._processor(images=image, text=self._text_prompt, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)

        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            box_threshold=self._box_threshold,
            text_threshold=self._text_threshold,
            target_sizes=[(h, w)],
        )[0]

        boxes = results["boxes"]
        scores = results["scores"]
        labels = results["labels"]

        if isinstance(boxes, torch.Tensor):
            boxes = boxes.detach().float().cpu().numpy()
        if isinstance(scores, torch.Tensor):
            scores = scores.detach().float().cpu().numpy()

        paired: List[Tuple[np.ndarray, float, str]] = []
        for i in range(len(boxes)):
            paired.append((boxes[i], float(scores[i]), str(labels[i])))

        paired.sort(key=lambda t: t[1], reverse=True)
        paired = paired[: self._max_prop]

        proposals: List[ProposalRecord] = []
        for i, (box, score, label) in enumerate(paired):
            x1, y1, x2, y2 = [float(x) for x in box.tolist()]
            proposals.append(
                ProposalRecord(
                    proposal_index=i,
                    bbox=BBox(
                        xyxy=(x1, y1, x2, y2),
                        score=score,
                        class_id=_label_to_class_id(label),
                        class_name=label,
                        logits=None,
                        track_id=None,
                        prev_frame_ref=None,
                    ),
                    meta={"prompt_phrase": label},
                )
            )

        proposals, cleanup_stats = apply_dino_proposal_cleanup(proposals, self._cleanup_cfg)
        branch_meta = dict(self.get_default_branch_meta())
        branch_meta["dino_proposal_cleanup_stats"] = cleanup_stats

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
            branch_meta=branch_meta,
        )
