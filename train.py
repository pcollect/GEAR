"""Train GEAR with Transolver on DrivAerML."""

import argparse
import itertools
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import (
    DrivAerMLDataset,
    fit_output_normalizer,
    geometry_arguments,
    move_batch,
    relative_l2,
)
from gear import GEAR, GEARConfig, MonotoneWithdrawalController
from gear import parameter_gradient_cosine
from models import Transolver, configure_precision
from preprocess import TRAIN_IDS


SEED = 20260727
EPOCHS = 200
POINTS = 70000


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", default="checkpoints/transolver_gear.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def forward_loss(model, batch, normalizer):
    prediction, hidden = model(batch["xyz"], batch["features"], return_hidden=True)
    prediction = normalizer.decode(prediction)
    task_loss = relative_l2(prediction, batch["target"]).sum()
    return hidden, task_loss


def utility_probe(model, gear, first, second, normalizer, device):
    first = move_batch(first, device)
    second = move_batch(second, device)
    model.train()
    first_hidden, first_task = forward_loss(model, first, normalizer)
    surrogate, _, _ = gear.regularize(
        first_task, first_hidden, first["xyz"], **geometry_arguments(first)
    )
    _, second_task = forward_loss(model, second, normalizer)
    utility = parameter_gradient_cosine(surrogate, second_task, model.parameters())
    model.zero_grad(set_to_none=True)
    return utility


def main():
    args = parse_args()
    configure_precision()
    set_seed()
    device = torch.device(args.device)
    train_dataset = DrivAerMLDataset(
        args.data_root, TRAIN_IDS, points=POINTS, sampling_seed=0
    )
    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    normalizer = fit_output_normalizer(train_dataset).to(device)

    model = Transolver(
        feature_dim=11, output_dim=4, hidden_dim=256,
        layers=8, heads=8, slices=32, dropout=0.0,
    ).to(device=device, dtype=torch.float32)
    set_seed()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, epochs=EPOCHS,
        steps_per_epoch=len(train_loader), pct_start=0.3,
    )
    gear = GEAR(GEARConfig())
    controller = MonotoneWithdrawalController(
        lr=0.04, ema=0.8, temperature=0.01, device=device
    )

    for epoch in range(EPOCHS):
        loader_iterator = iter(train_loader)
        first, second = next(loader_iterator), next(loader_iterator)
        # Probe the first two batches, then train on the same batches.
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            utility = utility_probe(model, gear, first, second, normalizer, device)
        survival, _ = controller.update(utility, enabled=epoch >= 10)

        model.train()
        task_total = 0.0
        geometry_total = 0.0
        for batch in itertools.chain((first, second), loader_iterator):
            batch = move_batch(batch, device)
            hidden, task_loss = forward_loss(model, batch, normalizer)
            surrogate, geometry_loss, _ = gear.regularize(
                task_loss, hidden, batch["xyz"],
                survival=survival, **geometry_arguments(batch),
            )
            optimizer.zero_grad(set_to_none=True)
            (task_loss + surrogate).backward()
            optimizer.step()
            scheduler.step()
            task_total += task_loss.item()
            geometry_total += geometry_loss.item()

        print(
            f"epoch={epoch + 1:03d} task={task_total / len(train_loader):.6f} "
            f"geometry={geometry_total / len(train_loader):.6f} "
            f"survival={survival:.3f} utility={utility:.6f} "
            f"lr={scheduler.get_last_lr()[0]:.8g}"
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": {k: v.cpu().half() for k, v in model.state_dict().items()},
            "manifest": {
                "seed": SEED,
                "device": str(device),
                "parameters": "float32",
                "export": "float16",
                "matmul_precision": torch.get_float32_matmul_precision(),
                "cuda_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                "autocast": False,
                "gradient_ratio": gear.config.gradient_ratio,
                "resolutions": gear.config.resolutions,
                "checkpoint": "final",
                "paper_notes": "No per-epoch validation. FP16 export, FP32 evaluation with TF32 on CUDA.",
            },
            "model_config": model.config,
            "normalizer": normalizer.state_dict(),
            "epoch": EPOCHS,
        },
        output_path,
    )


if __name__ == "__main__":
    main()
