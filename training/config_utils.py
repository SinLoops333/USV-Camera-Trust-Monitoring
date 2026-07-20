"""Load Phase 5 training configs and merge paths from paired_stack.yaml (swappable stacks)."""

from __future__ import annotations

import os
from typing import Any, Dict

import yaml


def load_yaml_path(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_under(root: str, p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(root, p)


def merge_paired_stack_paths(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    If `paired_stack_config` is set and `proposal_paired_manifest` is null,
    fill manifest path from the paired stack file. Record branch impl names for logging.
    """
    root = cfg["project_root"]
    rel_ps = cfg.get("paired_stack_config")
    if not rel_ps:
        return cfg
    ps_path = resolve_under(root, rel_ps)
    psc = load_yaml_path(ps_path)
    if cfg.get("proposal_paired_manifest") in (None, ""):
        mf = psc.get("proposal_paired_manifest")
        if mf:
            cfg["proposal_paired_manifest"] = mf
    pb = psc.get("proposal_branch") or {}
    cb = psc.get("context_branch") or {}
    cfg["branch_stack"] = {
        "proposal_branch_impl": pb.get("impl"),
        "context_branch_impl": cb.get("impl"),
        "paired_stack_config_resolved": ps_path,
    }
    return cfg
