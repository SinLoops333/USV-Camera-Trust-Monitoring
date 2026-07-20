"""Context adapter wrapping Phase 2 legacy WaterSeg (LinkNet checkpoint)."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import cv2
import numpy as np
import yaml

from paired.adapters.context_base import ContextBranchAdapter
from paired.schemas.context import (
    SCHEMA_VERSION as CTX_VER,
    ContextBranchOutput,
    ContextSummary,
    MaskReference,
)


class LegacyWaterSegAdapter(ContextBranchAdapter):
    branch_impl = "legacy_waterseg"

    def __init__(self, benchmark_yaml: str):
        with open(benchmark_yaml, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        import torch

        dev = cfg.get("device", "cuda")
        if dev == "cuda" and not torch.cuda.is_available():
            dev = "cpu"

        # Import Runner from benchmark models (single source of Phase 2 logic)
        import sys

        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        mdir = os.path.join(root, "models", "legacy_waterseg")
        if mdir not in sys.path:
            sys.path.insert(0, mdir)
        from infer import Runner  # type: ignore

        self._runner = Runner(cfg, dev)
        if self._runner.model is None:
            raise RuntimeError(f"legacy_waterseg failed to load: {self._runner.load_error}")

    def get_default_branch_meta(self) -> Dict[str, Any]:
        return {"phase2_checkpoint": True, "mask_encoding": "mono8_water_255"}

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
        water, meta = self._runner.infer_water_mask(bgr)
        if water is None:
            summary = ContextSummary(water_area_frac=0.0, extra={"error": meta})
            return ContextBranchOutput(
                schema_version=CTX_VER,
                branch_impl=self.branch_impl,
                frame_id=frame_id,
                bag_id=bag_id,
                timestamp_sec=float(timestamp_sec),
                source_frame_path=source_frame_path,
                mask=None,
                summary=summary,
                branch_meta=self.get_default_branch_meta(),
            )

        os.makedirs(mask_dir, exist_ok=True)
        mask_name = f"{frame_id}_water.png"
        mask_path = os.path.join(mask_dir, mask_name)
        cv2.imwrite(mask_path, water)

        shore = _shoreline_row_from_mask(water)
        summary = ContextSummary(
            water_area_frac=float(meta.get("water_area_frac", 0.0)),
            otsu_thr=float(meta["otsu_thr"]) if meta.get("otsu_thr") is not None else None,
            shoreline_row_approx=shore,
            extra={"mask_mean_u8": meta.get("mask_mean_u8")},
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
        )

    def load_water_binary_mask(self, context: ContextBranchOutput) -> np.ndarray:
        if context.mask is None:
            raise ValueError("no mask in context output")
        im = cv2.imread(context.mask.path, cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise FileNotFoundError(context.mask.path)
        return im


def _shoreline_row_from_mask(water_u8: np.ndarray) -> Optional[int]:
    """Approximate horizontal shoreline row (same heuristic as overlay node)."""
    water = water_u8 > 0
    h = water.shape[0]
    frac = water.mean(axis=1)
    for i in range(h - 2, 1, -1):
        if frac[i] < 0.5 <= frac[i + 1]:
            return int(i)
    return None
