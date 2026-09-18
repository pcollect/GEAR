"""DrivAerML loader for processed x_i.npy/y_i.npy cases."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


DEFAULT_SPLIT_FILE = Path(__file__).resolve().parent / "splits" / "drivaerml.json"


def load_case_split(path: str | Path = DEFAULT_SPLIT_FILE) -> dict[str, list[int]]:
    """Load the fixed DrivAerML train/test split used by the experiments."""
    split_path = Path(path)
    with split_path.open(encoding="utf-8") as handle:
        raw_split = json.load(handle)

    split: dict[str, list[int]] = {}
    seen: set[int] = set()
    for name in ("train", "test"):
        values = raw_split.get(name)
        if not isinstance(values, list) or not values:
            raise ValueError(f"{split_path}: '{name}' must be a non-empty list")
        if any(not isinstance(value, int) for value in values):
            raise ValueError(f"{split_path}: '{name}' must contain integer IDs")
        if len(values) != len(set(values)):
            raise ValueError(f"{split_path}: duplicate IDs in '{name}'")
        overlap = seen.intersection(values)
        if overlap:
            raise ValueError(f"{split_path}: IDs occur in multiple splits: {sorted(overlap)}")
        split[name] = values
        seen.update(values)
    return split


class DrivAerMLDataset(Dataset):
    """Load DrivAerML cases lazily and reproduce the 11-channel input."""

    feature_dim = 11
    output_dim = 4

    def __init__(
        self,
        root: str | Path,
        case_ids: list[int],
        points: int = 70000,
        seed: int = 0,
    ) -> None:
        self.root = Path(root)
        self.case_ids = list(case_ids)
        self.points = int(points)
        self.seed = int(seed)
        if not self.root.is_dir():
            raise FileNotFoundError(self.root)
        for case_id in self.case_ids:
            for prefix in ("x", "y"):
                path = self.root / f"{prefix}_{case_id}.npy"
                if not path.is_file():
                    raise FileNotFoundError(path)

    def __len__(self) -> int:
        return len(self.case_ids)

    def __getitem__(self, index: int):
        case_id = self.case_ids[index]
        x = np.load(self.root / f"x_{case_id}.npy", mmap_mode="r")
        y = np.load(self.root / f"y_{case_id}.npy", mmap_mode="r")
        if x.ndim != 2 or x.shape[1] != 7:
            raise ValueError(f"x_{case_id}.npy must have shape [N, 7]")
        if y.ndim != 2 or y.shape != (x.shape[0], 4):
            raise ValueError(f"y_{case_id}.npy must have shape [N, 4]")
        if self.points > 0:
            if x.shape[0] < self.points:
                raise ValueError(
                    f"case {case_id} has {x.shape[0]} points, fewer than {self.points}"
                )
            rng = np.random.default_rng(self.seed + case_id)
            selected = rng.choice(x.shape[0], self.points, replace=False)
            x = x[selected]
            y = y[selected]
        else:
            x = np.asarray(x)
            y = np.asarray(y)

        x_tensor = torch.from_numpy(np.asarray(x, dtype=np.float32).copy())
        target = torch.from_numpy(np.asarray(y, dtype=np.float32).copy())
        points = x_tensor.shape[0]
        flow = x_tensor.new_zeros((points, 3))
        flow[:, 0] = 1.0
        condition = x_tensor.new_full((points, 1), 0.3)
        inflow = torch.cat((flow, condition), dim=-1)
        return {
            "xyz": x_tensor[:, :3],
            "features": torch.cat((x_tensor, inflow), dim=-1),
            "target": target,
            "sdf": x_tensor[:, 3:4],
            "normal": x_tensor[:, 4:7],
            "flow": flow,
            "condition": condition,
        }


def move_batch(batch: dict[str, Tensor], device: torch.device):
    return {key: value.to(device) for key, value in batch.items()}


def geometry_arguments(batch: dict[str, Tensor]):
    return {
        key: batch[key]
        for key in ("sdf", "normal", "flow", "condition")
    }


def relative_l2(prediction: Tensor, target: Tensor) -> Tensor:
    difference = (prediction - target).flatten(start_dim=1).norm(dim=1)
    denominator = target.flatten(start_dim=1).norm(dim=1).clamp_min(1e-12)
    return difference / denominator
