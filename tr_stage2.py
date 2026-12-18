"""Stage 2: fine-tune Stage 1 weights with shallow-water residual constraints."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import cfg
from dataset import load_split
from loss import PhysicsInformedLoss
from models.unet_plus import Pred_model


def set_seed(seed: int) -> None:
    """Make the fine-tuning sequence reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(dataset, device: torch.device) -> Pred_model:
    """Create the same architecture used by Stage 1."""
    _, _, height, width = dataset.data.shape
    model = Pred_model(
        input_size=(len(cfg.INPUT_CHANNELS), cfg.INPUT_HOURS, height, width),
        out_chans=len(cfg.OUTPUT_CHANNELS),
        dropout_prob=cfg.DROPOUT_RATE,
    )
    return model.to(device)


def save_checkpoint(model: Pred_model, path: Path, epoch: int, loss: float) -> None:
    """Write the selected fine-tuned model atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "epoch": epoch, "validation_loss": loss}, temporary_path)
    temporary_path.replace(path)


def run_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    output_mean,
    output_std,
    training: bool,
) -> dict[str, float]:
    """Optimize or evaluate the composite objective for one epoch."""
    model.train(training)
    totals: dict[str, float] = {}
    sample_count = 0
    context_manager = torch.enable_grad if training else torch.no_grad
    with context_manager():
        for forcing, context, target, previous, physical, _, _ in tqdm(
            loader, desc="train" if training else "validation", leave=False
        ):
            forcing = forcing.to(device, non_blocking=True)
            context = context.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            previous = previous.to(device, non_blocking=True)
            physical = physical.to(device, non_blocking=True)
            prediction = model(forcing, context)
            losses = criterion(
                prediction,
                target,
                previous,
                physical,
                output_mean,
                output_std,
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                optimizer.step()
            batch_size = forcing.shape[0]
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach()) * batch_size
            sample_count += batch_size
    if sample_count == 0:
        raise ValueError("The data loader yielded no samples")
    return {name: value / sample_count for name, value in totals.items()}


def main() -> None:
    """Load the best Stage 1 weights and select the best Stage 2 checkpoint."""
    set_seed(cfg.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = load_split("train")
    validation_data = load_split("validation")
    train_loader = DataLoader(
        train_data,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=device.type == "cuda",
        generator=torch.Generator().manual_seed(cfg.SEED),
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    model = build_model(train_data, device)
    stage1_checkpoint = (
        cfg.PROJECT_ROOT
        / cfg.CHECKPOINT_DIR
        / f"seed-{cfg.SEED}"
        / "stage1"
        / "model_best.pth"
    )
    if not stage1_checkpoint.is_file():
        raise FileNotFoundError("Run `python tr_stage1.py` before Stage 2")
    stage1_state = torch.load(stage1_checkpoint, map_location=device)
    model.load_state_dict(stage1_state["model"])

    criterion = PhysicsInformedLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS)
    normalization = np.load(train_data.data_dir / "normalization.npz")
    output_mean = torch.as_tensor(
        normalization["mean"][list(cfg.OUTPUT_CHANNELS)], dtype=torch.float32, device=device
    )
    output_std = torch.as_tensor(
        normalization["std"][list(cfg.OUTPUT_CHANNELS)], dtype=torch.float32, device=device
    )
    checkpoint = (
        cfg.PROJECT_ROOT
        / cfg.CHECKPOINT_DIR
        / f"seed-{cfg.SEED}"
        / "stage2"
        / "model_best.pth"
    )
    log_path = (
        cfg.PROJECT_ROOT / cfg.LOG_DIR / f"seed-{cfg.SEED}" / "stage2.jsonl"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best_validation_loss = float("inf")

    print(f"Device: {device}")
    print(f"Loaded Stage 1 checkpoint: {stage1_checkpoint}")
    for epoch in range(1, cfg.EPOCHS + 1):
        training_losses = run_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            output_mean,
            output_std,
            training=True,
        )
        validation_losses = run_epoch(
            model,
            validation_loader,
            optimizer,
            criterion,
            device,
            output_mean,
            output_std,
            training=False,
        )
        scheduler.step()
        record = {
            "epoch": epoch,
            "training": training_losses,
            "validation": validation_losses,
            "learning_rate": scheduler.get_last_lr()[0],
        }
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(record) + "\n")
        validation_loss = validation_losses["total"]
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            save_checkpoint(model, checkpoint, epoch, validation_loss)
        print(
            f"Epoch {epoch:03d}/{cfg.EPOCHS}: "
            f"train={training_losses['total']:.6g}, "
            f"validation={validation_loss:.6g}"
        )
    print(f"Best Stage 2 checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
