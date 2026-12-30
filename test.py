"""Evaluate a trained Transolver checkpoint."""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from data import (
    DrivAerMLDataset,
    UnitTransformer,
    move_batch,
    relative_l2,
)
from models import Transolver, configure_precision
from preprocess import TEST_IDS


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    configure_precision()
    device = torch.device(args.device)
    dataset = DrivAerMLDataset(
        args.data_root, TEST_IDS, points=0
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = Transolver(**checkpoint["model_config"]).float()
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    normalizer = UnitTransformer.from_state_dict(
        checkpoint["normalizer"]
    ).to(device)

    mse_total = 0.0
    relative_total = 0.0
    samples = 0
    with torch.no_grad():
        for batch in loader:
            batch = move_batch(batch, device)
            prediction = normalizer.decode(
                model(batch["xyz"], batch["features"])
            )
            count = prediction.shape[0]
            mse_total += float(
                (prediction - batch["target"]).square().mean().item()
            ) * count
            relative_total += float(
                relative_l2(prediction, batch["target"]).sum().item()
            )
            samples += count
    print(f"mse={mse_total / samples:.8f}")
    print(f"relative_l2={relative_total / samples:.8f}")


if __name__ == "__main__":
    main()
