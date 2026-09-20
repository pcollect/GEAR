"""Evaluate a trained Transolver checkpoint."""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from data import (
    DEFAULT_SPLIT_FILE,
    DrivAerMLDataset,
    UnitTransformer,
    load_case_split,
    move_batch,
    relative_l2,
)
from models import Transolver


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split-file", default=str(DEFAULT_SPLIT_FILE))
    parser.add_argument(
        "--points", type=int, default=0,
        help="points per case; 0 evaluates the full mesh and requires batch-size 1",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device)
    if args.points == 0 and args.batch_size != 1:
        raise ValueError("full-mesh evaluation requires --batch-size 1")
    split = load_case_split(args.split_file)
    dataset = DrivAerMLDataset(
        args.data_root, split["test"], points=args.points
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    try:
        checkpoint = torch.load(
            args.checkpoint, map_location=device, weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(args.checkpoint, map_location=device)
    model = Transolver(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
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
