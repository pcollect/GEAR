import json
from pathlib import Path

import numpy as np

from data import DrivAerMLDataset, load_case_split


def test_load_case_split(tmp_path: Path):
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps({"train": [1, 3], "test": [2]}))
    assert load_case_split(split_path) == {"train": [1, 3], "test": [2]}


def test_drivaerml_shapes(tmp_path: Path):
    np.save(tmp_path / "x_1.npy", np.random.randn(16, 7).astype("float32"))
    np.save(tmp_path / "y_1.npy", np.random.randn(16, 4).astype("float32"))
    sample = DrivAerMLDataset(tmp_path, [1], points=8)[0]
    assert sample["xyz"].shape == (8, 3)
    assert sample["features"].shape == (8, 11)
    assert sample["target"].shape == (8, 4)
