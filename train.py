"""Train Transolver with the GEAR training-only objective."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data import (
    DrivAerMLDataset,
    geometry_arguments,
    move_batch,
    parse_case_ids,
    relative_l2,
)
from gear import GEAR, GEARConfig, MonotoneWithdrawalController
from gear import parameter_gradient_cosine
from models import Transolver


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--train-ids", required=True)
    parser.add_argument("--val-ids")
    parser.add_argument("--points", type=int, default=70000)
    parser.add_argument("--output", default="checkpoints/transolver_gear.pt")
    parser.add_argument("--method", choices=("gear", "baseline"), default="gear")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--slices", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--gear-ratio", type=float, default=0.1)
    parser.add_argument("--gear-resolutions", type=int, nargs="+", default=(4, 8))
    parser.add_argument("--withdrawal-warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def forward_loss(model, batch):
    prediction, hidden = model(
        batch["xyz"], batch["features"], return_hidden=True
    )
    task_loss = (prediction - batch["target"]).square().mean()
    return prediction, hidden, task_loss


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    mse_total = 0.0
    relative_total = 0.0
    samples = 0
    for batch in loader:
        batch = move_batch(batch, device)
        prediction = model(batch["xyz"], batch["features"])
        count = prediction.shape[0]
        mse_total += float((prediction - batch["target"]).square().mean().item()) * count
        relative_total += float(relative_l2(prediction, batch["target"]).sum().item())
        samples += count
    return mse_total / samples, relative_total / samples


def utility_probe(model, gear, loader, device):
    iterator = iter(loader)
    try:
        first = move_batch(next(iterator), device)
        second = move_batch(next(iterator), device)
    except StopIteration:
        return None
    model.train()
    _, first_hidden, first_task = forward_loss(model, first)
    surrogate, _, _ = gear.regularize(
        first_task,
        first_hidden,
        first["xyz"],
        **geometry_arguments(first),
    )
    _, _, second_task = forward_loss(model, second)
    utility = parameter_gradient_cosine(surrogate, second_task, model.parameters())
    model.zero_grad(set_to_none=True)
    return utility


def main():
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch size must be positive")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)

    train_dataset = DrivAerMLDataset(
        args.data_root,
        parse_case_ids(args.train_ids),
        points=args.points,
        seed=args.seed,
    )
    val_dataset = (
        DrivAerMLDataset(
            args.data_root,
            parse_case_ids(args.val_ids),
            points=args.points,
            seed=args.seed + 100000,
        )
        if args.val_ids
        else None
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    probe_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=False
    )
    val_loader = (
        DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
        if val_dataset
        else None
    )

    model = Transolver(
        feature_dim=train_dataset.feature_dim,
        output_dim=train_dataset.output_dim,
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        heads=args.heads,
        slices=args.slices,
        dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    gear = GEAR(
        GEARConfig(
            resolutions=tuple(args.gear_resolutions),
            gradient_ratio=args.gear_ratio,
        )
    )
    controller = MonotoneWithdrawalController(device=device)
    survival = 1.0
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_metric = math.inf

    for epoch in range(args.epochs):
        utility = None
        if args.method == "gear":
            utility = utility_probe(model, gear, probe_loader, device)
            if utility is not None:
                survival, _ = controller.update(
                    utility, enabled=epoch >= args.withdrawal_warmup
                )

        model.train()
        task_total = 0.0
        geometry_total = 0.0
        batches = 0
        for batch in train_loader:
            batch = move_batch(batch, device)
            _, hidden, task_loss = forward_loss(model, batch)
            geometry_value = 0.0
            total_loss = task_loss
            if args.method == "gear":
                surrogate, geometry_loss, _ = gear.regularize(
                    task_loss,
                    hidden,
                    batch["xyz"],
                    survival=survival,
                    **geometry_arguments(batch),
                )
                total_loss = task_loss + surrogate
                geometry_value = float(geometry_loss.item())
            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()
            task_total += float(task_loss.item())
            geometry_total += geometry_value
            batches += 1

        if val_loader:
            val_mse, val_relative = evaluate(model, val_loader, device)
            selection_metric = val_relative
        else:
            val_mse, val_relative = float("nan"), float("nan")
            selection_metric = task_total / max(1, batches)
        if selection_metric < best_metric:
            best_metric = selection_metric
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_config": model.config,
                    "method": args.method,
                    "epoch": epoch,
                },
                output_path,
            )
        print(
            f"epoch={epoch:03d} task={task_total / max(1, batches):.6f} "
            f"geometry={geometry_total / max(1, batches):.6f} "
            f"survival={survival:.3f} utility={utility} "
            f"val_mse={val_mse:.6f} val_rel_l2={val_relative:.6f}"
        )


if __name__ == "__main__":
    main()
