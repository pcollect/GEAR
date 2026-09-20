import json
import sys

import numpy as np
import torch

import train


def test_training_does_not_read_test_cases_and_saves_final_epoch(
    tmp_path, monkeypatch
):
    data_root = tmp_path / "data"
    data_root.mkdir()
    for case_id in (1, 2, 3, 4):
        np.save(
            data_root / f"x_{case_id}.npy",
            np.random.default_rng(case_id).normal(size=(12, 7)).astype("float32"),
        )
        np.save(
            data_root / f"y_{case_id}.npy",
            np.random.default_rng(case_id + 10).normal(size=(12, 4)).astype("float32"),
        )
    # Case 99 intentionally does not exist.  Training must never open it.
    split_file = tmp_path / "split.json"
    split_file.write_text(
        json.dumps({"train": [1, 2, 3, 4], "test": [99]}),
        encoding="utf-8",
    )
    output = tmp_path / "final.pt"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train.py",
            "--data-root",
            str(data_root),
            "--split-file",
            str(split_file),
            "--output",
            str(output),
            "--method",
            "baseline",
            "--epochs",
            "1",
            "--points",
            "8",
            "--hidden-dim",
            "16",
            "--layers",
            "1",
            "--heads",
            "4",
            "--slices",
            "4",
            "--device",
            "cpu",
        ],
    )
    train.main()
    checkpoint = torch.load(output, map_location="cpu", weights_only=True)
    assert checkpoint["epoch"] == 1
    assert checkpoint["protocol"]["epochs"] == 1
    assert checkpoint["protocol"]["train_cases"] == [1, 2, 3, 4]
    assert "normalizer" in checkpoint
