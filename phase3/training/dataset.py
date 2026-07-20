"""Config-driven dataset over proposal_paired_manifest + aligned ProposalContextPair JSON."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Set, Tuple

import torch
from torch.utils.data import Dataset

from paired.schemas.fusion import ProposalContextPair

from training.features import pair_target_iou, pair_to_global_input


def load_manifest_rows(manifest_path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def split_rows_by_bag(
    rows: List[Dict[str, Any]], val_bags: Set[str]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    train, val = [], []
    for r in rows:
        if r["bag_id"] in val_bags:
            val.append(r)
        else:
            train.append(r)
    return train, val


class PairedFusionDataset(Dataset):
    """One sample = one proposal row; loads aligned JSON on demand."""

    def __init__(self, project_root: str, rows: List[Dict[str, Any]]):
        self.project_root = project_root
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[idx]
        aligned_path = os.path.join(self.project_root, row["aligned_record_path"])
        with open(aligned_path, "r", encoding="utf-8") as f:
            pair = ProposalContextPair.from_dict(json.load(f))
        x = pair_to_global_input(pair)
        y = pair_target_iou(pair)
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32)
