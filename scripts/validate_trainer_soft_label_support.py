#!/usr/bin/env python3
"""Soft-label trainer support smoke test.

This validates that the reliability trainer can ingest both v2 binary
labels (``y_reliable`` ∈ {0, 1}) and v3 graded soft labels
(``target_value`` ∈ {0.0, 0.4, 0.7, 1.0}) without silent binarization,
and that the documented derived-binary projection
(``target_value >= 0.5``) collapses to the identity on v2.

What this script DOES:
  * loads a few v2 label rows and a few v3 label rows
  * reuses ``load_reliability_labels`` / ``PairedReliabilityDataset`` so
    we exercise the real code path, not a re-implementation
  * confirms v2 y values are ∈ {0.0, 1.0}
  * confirms v3 y values include soft values from {0.0, 0.4, 0.7, 1.0}
  * confirms the derived-binary projection gives the expected values
  * runs a tiny weighted-BCE forward with random weights on a
    one-batch synthetic tensor of v3 soft targets
  * runs ``classification_metrics`` on a v3-shaped synthetic prediction
    using the derived-binary reference

What this script DOES NOT do:
  * no real training epoch
  * no checkpoint save
  * no threshold calibration
  * no operating-point change
  * no v2/v3 label write / rewrite

Exit code 0 on success, non-zero on any failed assertion.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from training.dataset_reliability import (  # noqa: E402
    DERIVED_BINARY_THRESHOLD,
    detect_label_mode,
    derived_binary_from_target_value,
    label_target_value,
    load_reliability_labels,
    summarize_label_modes,
)
from training.train_reliability import (  # noqa: E402
    classification_metrics,
    derived_binary_np,
    soft_target_metrics,
    weighted_bce_logits,
)


V2_LABELS = os.path.join(_ROOT, "data/labels/reliability_proxy_v2_dino_mask2former.jsonl")
V3_LABELS = os.path.join(
    _ROOT, "data/labels/reliability_proxy_v3_dino_mask2former_enriched_v1.jsonl"
)


def _sample_records(label_by_key: Dict, n: int = 8) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for _k, v in label_by_key.items():
        out.append(v)
        if len(out) >= n:
            break
    return out


def main() -> int:
    results: List[Dict[str, Any]] = []

    def _check(name: str, ok: bool, detail: str = "") -> None:
        results.append({"check": name, "ok": bool(ok), "detail": detail})
        marker = "OK" if ok else "FAIL"
        print(f"[{marker}] {name}  {detail}".rstrip())

    # --- Load both label schemas ---------------------------------------------
    _check("v2 label file exists", os.path.isfile(V2_LABELS), V2_LABELS)
    _check("v3 label file exists", os.path.isfile(V3_LABELS), V3_LABELS)

    v2 = load_reliability_labels(V2_LABELS)
    v3 = load_reliability_labels(V3_LABELS)
    _check("v2 labels load non-empty", len(v2) > 0, f"n={len(v2)}")
    _check("v3 labels load non-empty", len(v3) > 0, f"n={len(v3)}")

    v2_sample = _sample_records(v2)
    v3_sample = _sample_records(v3)

    # --- label_target_value semantics ----------------------------------------
    v2_ys = [label_target_value(r) for r in v2_sample]
    v3_ys = [label_target_value(r) for r in v3_sample]

    v2_ok = all(y in (0.0, 1.0) for y in v2_ys)
    _check(
        "v2 target values ∈ {0.0, 1.0}",
        v2_ok,
        f"sample={v2_ys}",
    )

    v3_allowed = {0.0, 0.4, 0.7, 1.0}
    v3_ok = all(y in v3_allowed for y in v3_ys)
    _check(
        "v3 target values ∈ {0.0, 0.4, 0.7, 1.0}",
        v3_ok,
        f"sample={v3_ys}",
    )

    # v3 soft values (0.4, 0.7) must actually appear somewhere in the dataset.
    v3_full_ys = [label_target_value(r) for r in v3.values()]
    seen = set(v3_full_ys)
    has_soft = bool({0.4, 0.7} & seen)
    _check(
        "v3 dataset contains at least one soft value (0.4 or 0.7)",
        has_soft,
        f"distinct={sorted(seen)}",
    )

    # --- mode detection ------------------------------------------------------
    v2_modes = {detect_label_mode(r) for r in v2_sample}
    v3_modes = {detect_label_mode(r) for r in v3_sample}
    _check("v2 detected as binary_v2", v2_modes == {"binary_v2"}, str(v2_modes))
    _check("v3 detected as soft_v3", v3_modes == {"soft_v3"}, str(v3_modes))

    # --- derived-binary projection -------------------------------------------
    # For v2 records this must be identity: lab['y_reliable'] == derived.
    ident_ok = True
    for r in v2_sample:
        y = label_target_value(r)
        d = derived_binary_from_target_value(y)
        if int(y) != d:
            ident_ok = False
            break
    _check("derived-binary is identity on v2", ident_ok)

    # For v3, documented projection: {useful_clear, useful_degraded} -> 1,
    # {ambiguous, not_useful} -> 0.
    proj_ok = True
    expected = {"useful_clear": 1, "useful_degraded": 1, "ambiguous": 0, "not_useful": 0}
    for r in v3.values():
        lvl = r.get("target_level")
        if lvl is None:
            continue
        y = label_target_value(r)
        d = derived_binary_from_target_value(y)
        if expected.get(lvl) != d:
            proj_ok = False
            break
    _check(
        "derived-binary matches documented v3 projection (target_level -> 0/1)",
        proj_ok,
    )

    # --- weighted BCE on soft targets ----------------------------------------
    torch.manual_seed(0)
    logits = torch.randn(32)
    soft_targets = torch.tensor(
        np.random.default_rng(0).choice([0.0, 0.4, 0.7, 1.0], size=32).astype(np.float32)
    )
    w = torch.ones(32)
    loss = weighted_bce_logits(logits, soft_targets, w)
    finite = torch.isfinite(loss).item()
    _check(
        "weighted_bce_logits finite on v3 soft targets",
        bool(finite),
        f"loss={loss.item():.4f}",
    )

    # --- classification_metrics on derived-binary y_ref ----------------------
    rng = np.random.default_rng(1)
    y_soft = rng.choice([0.0, 0.4, 0.7, 1.0], size=256)
    y_score = rng.random(256)
    y_ref = derived_binary_np(y_soft)
    cls = classification_metrics(y_ref, y_score)
    cls_ok = "pr_auc" in cls and not np.isnan(cls["pr_auc"])
    _check(
        "classification_metrics works on derived-binary y_ref (v3 synthetic)",
        cls_ok,
        f"pr_auc={cls.get('pr_auc')}",
    )

    soft_m = soft_target_metrics(y_soft, y_score)
    soft_ok = soft_m["n"] == 256 and soft_m["mse"] > 0
    _check(
        "soft_target_metrics returns MSE/MAE on v3 synthetic",
        soft_ok,
        f"mse={soft_m['mse']:.4f} mae={soft_m['mae']:.4f}",
    )

    # --- summarize_label_modes ----------------------------------------------
    v2_info = summarize_label_modes(v2)
    v3_info = summarize_label_modes(v3)
    _check(
        "summarize_label_modes(v2).label_mode == binary_v2",
        v2_info["label_mode"] == "binary_v2",
        json.dumps(v2_info),
    )
    _check(
        "summarize_label_modes(v3).label_mode == soft_v3",
        v3_info["label_mode"] == "soft_v3",
        json.dumps(v3_info),
    )

    # --- Print final verdict -------------------------------------------------
    n_ok = sum(1 for r in results if r["ok"])
    n_total = len(results)
    print()
    print(f"PASS: {n_ok}/{n_total} checks")
    print(f"DERIVED_BINARY_THRESHOLD = {DERIVED_BINARY_THRESHOLD}")

    # Machine-readable dump for CI / findings report.
    out_dir = os.path.join(
        _ROOT, "outputs/phase5_reliability/v3_soft_label_support_review"
    )
    os.makedirs(out_dir, exist_ok=True)
    dump_path = os.path.join(out_dir, "validator_last_run.json")
    with open(dump_path, "w", encoding="utf-8") as f:
        json.dump({"results": results, "n_ok": n_ok, "n_total": n_total}, f, indent=2)
    print(f"Wrote {dump_path}")

    return 0 if n_ok == n_total else 1


if __name__ == "__main__":
    sys.exit(main())
