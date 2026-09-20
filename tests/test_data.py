import json
from pathlib import Path

import numpy as np

from data import DrivAerMLDataset, fit_output_normalizer, load_case_split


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


def test_sampling_uses_one_fixed_rng_stream(tmp_path: Path):
    for case_id in (1, 2):
        values = np.arange(20, dtype="float32")[:, None]
        x = np.concatenate((values, np.zeros((20, 6), dtype="float32")), axis=1)
        y = np.repeat(values, 4, axis=1)
        np.save(tmp_path / f"x_{case_id}.npy", x)
        np.save(tmp_path / f"y_{case_id}.npy", y)
    dataset = DrivAerMLDataset(tmp_path, [1, 2], points=8, sampling_seed=0)
    rng = np.random.default_rng(0)
    expected = [rng.choice(20, 8, replace=False) for _ in range(2)]
    for index in range(2):
        np.testing.assert_array_equal(
            dataset[index]["xyz"][:, 0].numpy(), expected[index]
        )


def test_output_normalizer_round_trip(tmp_path: Path):
    x = np.random.randn(16, 7).astype("float32")
    y = np.random.randn(16, 4).astype("float32")
    np.save(tmp_path / "x_1.npy", x)
    np.save(tmp_path / "y_1.npy", y)
    dataset = DrivAerMLDataset(tmp_path, [1], points=16)
    normalizer = fit_output_normalizer(dataset)
    target = dataset[0]["target"].unsqueeze(0)
    torch_target = normalizer.decode(normalizer.encode(target))
    np.testing.assert_allclose(
        torch_target.numpy(), target.numpy(), rtol=1e-6, atol=1e-6
    )
