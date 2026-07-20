"""Instantiate ContextBranchAdapter from paired_stack context_branch config."""

from __future__ import annotations

from typing import Any, Dict

import yaml

from paired.adapters.context_base import ContextBranchAdapter
from paired.adapters.hf_ade_semantic_water_adapter import HFADESemanticWaterAdapter
from paired.adapters.legacy_waterseg_adapter import LegacyWaterSegAdapter


def load_context_adapter(context_branch: Dict[str, Any], benchmark_yaml: str) -> ContextBranchAdapter:
    impl = str(context_branch.get("impl", "legacy_waterseg"))
    if impl == "legacy_waterseg":
        return LegacyWaterSegAdapter(benchmark_yaml)
    if impl == "segformer_b0_ade":
        return HFADESemanticWaterAdapter(
            branch_impl=impl,
            benchmark_yaml=benchmark_yaml,
            backend="segformer",
            context_overrides=context_branch,
        )
    if impl == "mask2former_swin_tiny_ade":
        return HFADESemanticWaterAdapter(
            branch_impl=impl,
            benchmark_yaml=benchmark_yaml,
            backend="mask2former",
            context_overrides=context_branch,
        )
    raise ValueError(
        f"Unknown context_branch.impl={impl!r}; expected legacy_waterseg, segformer_b0_ade, mask2former_swin_tiny_ade"
    )


def load_benchmark_device(benchmark_yaml: str) -> str:
    with open(benchmark_yaml, "r", encoding="utf-8") as f:
        bench = yaml.safe_load(f)
    return str(bench.get("device", "cpu"))
