"""
EXPERIMENT ONLY: Hugging Face Grounding DINO (zero-shot text prompts).

Produces `ProposalBranchOutput`-compatible dicts without registering a new
`ProposalBranchAdapter` in the main paired pipeline.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

from paired.schemas.proposal import BBox, ProposalBranchOutput, ProposalRecord, SCHEMA_VERSION as PROP_VER


def _label_to_class_id(label: str) -> int:
    h = hashlib.md5(label.encode("utf-8")).hexdigest()
    return int(h[:8], 16) % 900_000 + 100_000


class GroundingDinoSupplementalDetector:
    """Loads HF Grounding DINO once; `predict_frame_bgr` matches YOLO adapter inputs."""

    def __init__(
        self,
        *,
        model_id: str,
        text_prompt: str,
        device: str = "cuda",
        box_threshold: float = 0.25,
        text_threshold: float = 0.25,
        max_proposals_per_frame: int = 50,
    ):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.branch_impl = "grounding_dino_supplement"
        self._model_id = model_id
        self._text_prompt = text_prompt.strip()
        self._device = torch.device(device if device == "cuda" and torch.cuda.is_available() else "cpu")
        self._box_threshold = float(box_threshold)
        self._text_threshold = float(text_threshold)
        self._max_prop = int(max_proposals_per_frame)

        self._processor = AutoProcessor.from_pretrained(model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        self._model.to(self._device)
        self._model.eval()

    def get_branch_meta(self) -> Dict[str, Any]:
        return {
            "experiment": "detector_coverage_diagnostic",
            "hf_model_id": self._model_id,
            "box_threshold": self._box_threshold,
            "text_threshold": self._text_threshold,
            "text_prompt": self._text_prompt,
            "max_proposals_per_frame": self._max_prop,
            "backend": "transformers.GroundingDinoForObjectDetection",
        }

    def predict_frame_bgr(
        self,
        bgr: np.ndarray,
        *,
        frame_id: str,
        bag_id: str,
        timestamp_sec: float,
        source_frame_path: str,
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
            branch_meta=self.get_branch_meta(),
        )
