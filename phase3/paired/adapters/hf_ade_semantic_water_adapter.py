"""HF SegFormer / Mask2Former on ADE20K: collapse water-like classes to a binary water mask (mono8_water_255)."""

from __future__ import annotations

import os
from typing import Any, Dict, FrozenSet, List, Literal, Optional

import cv2
import numpy as np
import torch
import yaml
from PIL import Image

from paired.adapters.context_base import ContextBranchAdapter
from paired.schemas.context import (
    SCHEMA_VERSION as CTX_VER,
    ContextBranchOutput,
    ContextSummary,
    MaskReference,
)

# ADE20K (150-class) ids that approximate navigable water / open water for USV context.
# From SegformerConfig.id2label for nvidia/segformer-b0-finetuned-ade-512-512
DEFAULT_ADE_WATER_CLASS_IDS: FrozenSet[int] = frozenset({21, 26, 60, 104, 109, 113, 128})


def _shoreline_row_from_mask(water_u8: np.ndarray) -> Optional[int]:
    water = water_u8 > 0
    h = water.shape[0]
    frac = water.mean(axis=1)
    for i in range(h - 2, 1, -1):
        if frac[i] < 0.5 <= frac[i + 1]:
            return int(i)
    return None


class HFADESemanticWaterAdapter(ContextBranchAdapter):
    """
    Runs SegFormer or Mask2Former (ADE20K semantic) and exports a binary water mask
    compatible with proposal_context alignment (same encoding as legacy_waterseg).
    """

    def __init__(
        self,
        *,
        branch_impl: str,
        benchmark_yaml: str,
        backend: Literal["segformer", "mask2former"],
        context_overrides: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.branch_impl = branch_impl
        self._backend = backend
        context_overrides = context_overrides or {}

        with open(benchmark_yaml, "r", encoding="utf-8") as f:
            bench = yaml.safe_load(f)
        dev = str(bench.get("device", "cuda"))
        if dev == "cuda" and not torch.cuda.is_available():
            dev = "cpu"
        self._device = torch.device(dev)

        ids = context_overrides.get("ade_water_class_ids")
        if ids is None:
            self._water_ids: FrozenSet[int] = DEFAULT_ADE_WATER_CLASS_IDS
        else:
            self._water_ids = frozenset(int(x) for x in ids)

        if backend == "segformer":
            mid = (context_overrides.get("segformer") or {}).get("model_id") or bench.get("segformer", {}).get(
                "model_id", "nvidia/segformer-b0-finetuned-ade-512-512"
            )
            from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

            self._processor = SegformerImageProcessor.from_pretrained(mid)
            self._model = SegformerForSemanticSegmentation.from_pretrained(mid)
        else:
            mid = (context_overrides.get("mask2former") or {}).get("model_id") or bench.get("mask2former", {}).get(
                "model_id", "facebook/mask2former-swin-tiny-ade-semantic"
            )
            from transformers import Mask2FormerForUniversalSegmentation, Mask2FormerImageProcessor

            self._processor = Mask2FormerImageProcessor.from_pretrained(mid)
            self._model = Mask2FormerForUniversalSegmentation.from_pretrained(mid)

        self._model.to(self._device)
        self._model.eval()
        self._model_id = mid

    def get_default_branch_meta(self) -> Dict[str, Any]:
        return {
            "hf_model_id": self._model_id,
            "backend": self._backend,
            "ade_water_class_ids": sorted(self._water_ids),
            "mask_encoding": "mono8_water_255",
        }

    def _predict_semantic_ids(self, bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        inputs = self._processor(images=pil, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            out = self._model(**inputs)
        if self._backend == "segformer":
            logits = out.logits
            up = torch.nn.functional.interpolate(
                logits,
                size=pil.size[::-1],
                mode="bilinear",
                align_corners=False,
            )
            pred = up.argmax(dim=1)[0].cpu().numpy().astype(np.int32)
        else:
            seg = self._processor.post_process_semantic_segmentation(out, target_sizes=[pil.size[::-1]])[0]
            pred = seg.cpu().numpy().astype(np.int32)
        return pred

    def predict_frame(
        self,
        bgr: np.ndarray,
        *,
        frame_id: str,
        bag_id: str,
        timestamp_sec: float,
        source_frame_path: str,
        mask_dir: str,
        **kwargs: Any,
    ) -> ContextBranchOutput:
        pred = self._predict_semantic_ids(bgr)
        water = np.isin(pred, list(self._water_ids)).astype(np.uint8) * 255
        water_area_frac = float(np.mean(water > 0))

        os.makedirs(mask_dir, exist_ok=True)
        mask_name = f"{frame_id}_water.png"
        mask_path = os.path.join(mask_dir, mask_name)
        cv2.imwrite(mask_path, water)

        u, cts = np.unique(pred, return_counts=True)
        frac: Dict[int, float] = {int(i): float(ct) / pred.size for i, ct in zip(u, cts)}
        top = [[int(k), float(v)] for k, v in sorted(frac.items(), key=lambda x: -x[1])[:8]]

        shore = _shoreline_row_from_mask(water)
        summary = ContextSummary(
            water_area_frac=water_area_frac,
            otsu_thr=None,
            shoreline_row_approx=shore,
            extra={"ade_top_class_fracs": top},
        )

        return ContextBranchOutput(
            schema_version=CTX_VER,
            branch_impl=self.branch_impl,
            frame_id=frame_id,
            bag_id=bag_id,
            timestamp_sec=float(timestamp_sec),
            source_frame_path=source_frame_path,
            mask=MaskReference(path=mask_path, format="png_u8", encoding="mono8_water_255"),
            summary=summary,
            branch_meta=self.get_default_branch_meta(),
            semantic_class_histogram=top,
        )

    def load_water_binary_mask(self, context: ContextBranchOutput) -> np.ndarray:
        if context.mask is None:
            raise ValueError("no mask in context output")
        im = cv2.imread(context.mask.path, cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(context.mask.path)
        return im
