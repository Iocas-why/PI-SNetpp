"""Stage 1: train PI-SNet++ using the manuscript data-fidelity objective."""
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
from loss import masked_data_loss
from models.unet_plus import Pred_model


def set_seed(seed: int) -> None:
    """Make the model initialization and batch ordering reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(dataset, device: torch.device) -> Pred_model:
    """Create the PI-SNet++ model for the prepared grid dimensions."""
    _, _, height, width = dataset.data.shape
    model = Pred_model(
        input_size=(len(cfg.INPUT_CHANNELS), cfg.INPUT_HOURS, height, width),
        out_chans=len(cfg.OUTPUT_CHANNELS),
        dropout_prob=cfg.DROPOUT_RATE,
    )
    return model.to(device)


def save_checkpoint(model: Pred_model, path: Path, epoch: int, loss: float) -> None:
    """Write a checkpoint atomically so interrupted runs keep the last valid file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "epoch": epoch, "validation_loss": loss}, temporary_path)
    temporary_path.replace(path)


def run_epoch(model, loader, optimizer, device, output_mean, output_std, training: bool) -> float:
    """Run one data-loss training or validation epoch."""
    model.train(training)
    weighted_loss = 0.0
    sample_count = 0
    context_manager = torch.enable_grad if training else torch.no_grad
    with context_manager():
        for forcing, context, target, _, physical, _, _ in tqdm(
            loader, desc="train" if training else "validation", leave=False
        ):
            forcing = forcing.to(device, non_blocking=True)
            context = context.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            wet_mask = physical[:, 0].to(device, non_blocking=True)
            prediction = model(forcing, context)
            loss = masked_data_loss(prediction, target, wet_mask)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            batch_size = forcing.shape[0]
            weighted_loss += float(loss.detach()) * batch_size
            sample_count += batch_size
    if sample_count == 0:
        raise ValueError("The data loader yielded no samples")
    return weighted_loss / sample_count


def main() -> None:
    """Train, validate, and select the best Stage 1 checkpoint."""
    set_seed(cfg.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = load_split("train")
    validation_data = load_split("validation")
    generator = torch.Generator().manual_seed(cfg.SEED)
    train_loader = DataLoader(
        train_data,
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=device.type == "cuda",
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    model = build_model(train_data, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.EPOCHS)
    output_mean = torch.as_tensor(
        train_data.mean[list(cfg.OUTPUT_CHANNELS)], dtype=torch.float32, device=device
    )
    output_std = torch.as_tensor(
        train_data.std[list(cfg.OUTPUT_CHANNELS)], dtype=torch.float32, device=device
    )
    checkpoint = (
        cfg.PROJECT_ROOT
        / cfg.CHECKPOINT_DIR
        / f"seed-{cfg.SEED}"
        / "stage1"
        / "model_best.pth"
    )
    log_path = (
        cfg.PROJECT_ROOT / cfg.LOG_DIR / f"seed-{cfg.SEED}" / "stage1.jsonl"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best_validation_loss = float("inf")

    print(f"Device: {device}")
    print(f"Training windows: {len(train_data)} | validation windows: {len(validation_data)}")
    for epoch in range(1, cfg.EPOCHS + 1):
        training_loss = run_epoch(
            model, train_loader, optimizer, device, output_mean, output_std, training=True
        )
        validation_loss = run_epoch(
            model, validation_loader, optimizer, device, output_mean, output_std, training=False
        )
        scheduler.step()
        record = {
            "epoch": epoch,
            "training_data_loss": training_loss,
            "validation_data_loss": validation_loss,
            "learning_rate": scheduler.get_last_lr()[0],
        }
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(json.dumps(record) + "\n")
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            save_checkpoint(model, checkpoint, epoch, validation_loss)
        print(
            f"Epoch {epoch:03d}/{cfg.EPOCHS}: "
            f"train={training_loss:.6g}, validation={validation_loss:.6g}"
        )
    print(f"Best Stage 1 checkpoint: {checkpoint}")


if __name__ == "__main__":
    main()
