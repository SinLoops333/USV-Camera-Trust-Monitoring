"""Dataset: aligned ProposalContextPair + external proxy reliability labels.

Label-schema compatibility:

  * v2 (``reliability_proxy_label_v2``): binary ``y_reliable ∈ {0, 1}``.
  * v3 (``reliability_proxy_label_v3``): graded soft target ``target_value``
    ∈ {0.0, 0.4, 0.7, 1.0} (``not_useful``, ``ambiguous``, ``useful_degraded``,
    ``useful_clear``). There is no ``y_reliable`` field.

The dataset prefers ``target_value`` when present so v3 soft training works,
and falls back to ``y_reliable`` so v2 training is byte-stable. Callers that
want to distinguish the two modes can use :func:`detect_label_mode` /
:func:`label_target_value`.

Derived-binary projection (for metrics / checkpoint selection only, not
training): ``target_value >= 0.5`` → positive, else negative. This matches
the v3 label-distribution review's "useful_clear ∪ useful_degraded → 1"
documented projection and is identity on v2 labels (already ∈ {0, 1}).
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import Dataset

from paired.schemas.fusion import ProposalContextPair

from training.features import pair_to_handcrafted_fusion_vector


DERIVED_BINARY_THRESHOLD = 0.5


def load_reliability_labels(path: str) -> Dict[Tuple[str, int], Dict[str, Any]]:
    """Map (frame_id, proposal_index) -> label record."""
    out: Dict[Tuple[str, int], Dict[str, Any]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = (rec["frame_id"], int(rec["proposal_index"]))
            out[key] = rec
    return out


def label_target_value(lab: Dict[str, Any]) -> float:
    """Return the soft / binary training target for a single label record.

    Preference order:
      1. ``target_value`` (v3 soft/graded label, already ∈ [0, 1]).
      2. ``y_reliable``   (v2 binary label; cast to float {0.0, 1.0}).

    Raises ``KeyError`` if neither is present. This is intentionally strict
    so we never silently invent a target for an unrecognized schema.
    """
    if "target_value" in lab and lab["target_value"] is not None:
        return float(lab["target_value"])
    if "y_reliable" in lab and lab["y_reliable"] is not None:
        return float(lab["y_reliable"])
    raise KeyError(
        "Label record has neither 'target_value' (v3) nor 'y_reliable' (v2); "
        "cannot assign a training target. "
        f"Available keys: {sorted(lab.keys())}"
    )


def detect_label_mode(lab: Dict[str, Any]) -> str:
    """Return 'soft_v3' if target_value is present, else 'binary_v2'."""
    if "target_value" in lab and lab["target_value"] is not None:
        return "soft_v3"
    return "binary_v2"


def derived_binary_from_target_value(
    target_value: float,
    threshold: float = DERIVED_BINARY_THRESHOLD,
) -> int:
    """Documented projection for metrics only.

    For v2 labels (exact 0.0 / 1.0) this is the identity. For v3 labels
    ({0.0, 0.4, 0.7, 1.0}) this maps useful_clear / useful_degraded → 1 and
    ambiguous / not_useful → 0, matching the v3 distribution-review
    projection. This projection is NEVER used for the training loss.
    """
    return 1 if float(target_value) >= threshold else 0


class PairedReliabilityDataset(Dataset):
    """Loads handcrafted fusion features; labels and weights from label artifact only.

    Returns a (x, y, w) triple per sample, where ``y`` is the soft/graded
    ``target_value`` if available, otherwise the v2 binary ``y_reliable``.
    The returned tensor shape and dtype are unchanged from the v2-only
    implementation, so the rest of the training loop is not affected.
    """

    def __init__(
        self,
        project_root: str,
        manifest_rows: List[Dict[str, Any]],
        label_by_key: Dict[Tuple[str, int], Dict[str, Any]],
    ):
        self.project_root = project_root
        self.rows = manifest_rows
        self.label_by_key = label_by_key

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        row = self.rows[idx]
        key = (row["frame_id"], int(row["proposal_index"]))
        if key not in self.label_by_key:
            raise KeyError(f"Missing label for {key}; run label generator first.")
        lab = self.label_by_key[key]
        aligned_path = os.path.join(self.project_root, row["aligned_record_path"])
        with open(aligned_path, "r", encoding="utf-8") as f:
            pair = ProposalContextPair.from_dict(json.load(f))
        x = pair_to_handcrafted_fusion_vector(pair)
        y = label_target_value(lab)
        if "sample_weight" not in lab or lab["sample_weight"] is None:
            raise KeyError(
                f"Label record for {key} missing required 'sample_weight'. "
                "Both v2 and v3 label schemas set sample_weight per-rule; "
                "do not silently default."
            )
        w = float(lab["sample_weight"])
        return (
            torch.from_numpy(x),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(w, dtype=torch.float32),
        )


def summarize_label_modes(
    label_by_key: Dict[Tuple[str, int], Dict[str, Any]],
) -> Dict[str, Any]:
    """Quick dataset-wide mode report used in training summary.json."""
    n = len(label_by_key)
    modes: Dict[str, int] = {"soft_v3": 0, "binary_v2": 0}
    target_levels: Dict[str, int] = {}
    for lab in label_by_key.values():
        modes[detect_label_mode(lab)] += 1
        tl = lab.get("target_level")
        if tl is not None:
            target_levels[tl] = target_levels.get(tl, 0) + 1
    if modes["soft_v3"] and modes["binary_v2"]:
        mode = "mixed"
    elif modes["soft_v3"]:
        mode = "soft_v3"
    else:
        mode = "binary_v2"
    return {
        "n_labels": n,
        "label_mode": mode,
        "mode_counts": modes,
        "target_level_counts": target_levels,
        "target_source": "target_value" if modes["soft_v3"] else "y_reliable",
        "metric_target_source": (
            "derived_binary_from_target_value_gte_0p5"
            if modes["soft_v3"]
            else "y_reliable"
        ),
    }


def filter_rows_with_labels(
    rows: List[Dict[str, Any]], label_by_key: Dict[Tuple[str, int], Dict[str, Any]]
) -> List[Dict[str, Any]]:
    out = []
    for r in rows:
        k = (r["frame_id"], int(r["proposal_index"]))
        if k in label_by_key:
            out.append(r)
    return out
