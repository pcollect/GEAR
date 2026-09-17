from pathlib import Path

import numpy as np

from data import DrivAerMLDataset, parse_case_ids


def test_parse_case_ids():
    assert parse_case_ids("1-3,7,9-10") == [1, 2, 3, 7, 9, 10]


def test_drivaerml_shapes(tmp_path: Path):
    np.save(tmp_path / "x_1.npy", np.random.randn(16, 7).astype("float32"))
    np.save(tmp_path / "y_1.npy", np.random.randn(16, 4).astype("float32"))
    sample = DrivAerMLDataset(tmp_path, [1], points=8)[0]
    assert sample["xyz"].shape == (8, 3)
    assert sample["features"].shape == (8, 11)
    assert sample["target"].shape == (8, 4)

