"""Train Transolver with the GEAR training-only objective."""

from __future__ import annotations

import argparse
import itertools
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import (
    DEFAULT_SPLIT_FILE,
    DrivAerMLDataset,
    UnitTransformer,
    fit_output_normalizer,
    geometry_arguments,
    load_case_split,
    move_batch,
    relative_l2,
)
from gear import GEAR, GEARConfig, MonotoneWithdrawalController
from gear import parameter_gradient_cosine
from models import Transolver


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--split-file", default=str(DEFAULT_SPLIT_FILE))
    parser.add_argument("--points", type=int, default=70000)
    parser.add_argument("--output", default="checkpoints/transolver_gear.pt")
    parser.add_argument("--method", choices=("gear", "baseline"), default="gear")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--slices", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--pct-start", type=float, default=0.3)
    parser.add_argument("--gear-ratio", type=float, default=0.16)
    parser.add_argument("--gear-resolutions", type=int, nargs="+", default=(4, 8))
    parser.add_argument("--withdrawal-lr", type=float, default=0.04)
    parser.add_argument("--withdrawal-ema", type=float, default=0.8)
    parser.add_argument("--withdrawal-temperature", type=float, default=0.01)
    parser.add_argument("--withdrawal-warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def forward_loss(model, batch, normalizer: UnitTransformer):
    prediction, hidden = model(
        batch["xyz"], batch["features"], return_hidden=True
    )
    prediction = normalizer.decode(prediction)
    task_loss = relative_l2(prediction, batch["target"]).sum()
    return prediction, hidden, task_loss


def utility_probe(model, gear, first, second, normalizer, device):
    """Measure next-batch utility without advancing the training RNG."""
    first = move_batch(first, device)
    second = move_batch(second, device)
    model.train()
    _, first_hidden, first_task = forward_loss(model, first, normalizer)
    surrogate, _, _ = gear.regularize(
        first_task,
        first_hidden,
        first["xyz"],
        **geometry_arguments(first),
    )
    _, _, second_task = forward_loss(model, second, normalizer)
    utility = parameter_gradient_cosine(surrogate, second_task, model.parameters())
    model.zero_grad(set_to_none=True)
    return utility


def main():
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch size must be positive")
    if not 0.0 < args.pct_start <= 1.0:
        raise ValueError("pct-start must be in (0, 1]")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device)
    split = load_case_split(args.split_file)

    train_dataset = DrivAerMLDataset(
        args.data_root,
        split["train"],
        points=args.points,
        sampling_seed=0,
    )
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    normalizer = fit_output_normalizer(train_dataset).to(device)

    model = Transolver(
        feature_dim=train_dataset.feature_dim,
        output_dim=train_dataset.output_dim,
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        heads=args.heads,
        slices=args.slices,
        dropout=args.dropout,
    ).to(device)
    # The experiment resets the training RNG after model construction so model
    # initialization and DataLoader shuffling both start from the reported seed.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=args.pct_start,
    )
    gear = GEAR(
        GEARConfig(
            resolutions=tuple(args.gear_resolutions),
            gradient_ratio=args.gear_ratio,
        )
    )
    controller = MonotoneWithdrawalController(
        lr=args.withdrawal_lr,
        ema=args.withdrawal_ema,
        temperature=args.withdrawal_temperature,
        device=device,
    )
    survival = 1.0
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        utility = None
        epoch_batches = train_loader
        if args.method == "gear":
            loader_iterator = iter(train_loader)
            buffered = list(itertools.islice(loader_iterator, 2))
            if len(buffered) != 2:
                raise RuntimeError("GEAR requires at least two training batches")
            cpu_rng = torch.get_rng_state()
            cuda_rng = (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            )
            try:
                utility = utility_probe(
                    model, gear, buffered[0], buffered[1], normalizer, device
                )
            finally:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state_all(cuda_rng)
            survival, _ = controller.update(
                utility, enabled=epoch >= args.withdrawal_warmup
            )
            epoch_batches = itertools.chain(buffered, loader_iterator)

        model.train()
        task_total = 0.0
        geometry_total = 0.0
        batches = 0
        samples = 0
        for batch in epoch_batches:
            batch = move_batch(batch, device)
            _, hidden, task_loss = forward_loss(model, batch, normalizer)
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
            scheduler.step()
            task_total += float(task_loss.item())
            geometry_total += geometry_value
            batches += 1
            samples += batch["target"].shape[0]

        print(
            f"epoch={epoch + 1:03d} task={task_total / max(1, samples):.6f} "
            f"geometry={geometry_total / max(1, batches):.6f} "
            f"survival={survival:.3f} utility={utility} "
            f"lr={scheduler.get_last_lr()[0]:.8g}"
        )

    # The reported protocol uses a fixed training budget.  No validation or
    # test metric is consulted, and the final epoch is the released model.
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": model.config,
            "normalizer": normalizer.state_dict(),
            "method": args.method,
            "epoch": args.epochs,
            "protocol": {
                "epochs": args.epochs,
                "seed": args.seed,
                "sampling_seed": 0,
                "optimizer": "AdamW",
                "scheduler": "OneCycleLR",
                "pct_start": args.pct_start,
                "gear_ratio": args.gear_ratio,
                "gear_resolutions": list(args.gear_resolutions),
                "alignment_layer": 0,
                "withdrawal_lr": args.withdrawal_lr,
                "withdrawal_ema": args.withdrawal_ema,
                "withdrawal_temperature": args.withdrawal_temperature,
                "withdrawal_warmup": args.withdrawal_warmup,
                "train_cases": split["train"],
            },
        },
        output_path,
    )


if __name__ == "__main__":
    main()
