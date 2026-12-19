"""Train SNet++ with optional physics-informed fine-tuning."""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import cfg
from dataset import load_split
from loss import PhysicsInformedLoss, masked_data_loss
from models.SNetpp import Pred_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(dataset, device: torch.device) -> Pred_model:
    _, _, height, width = dataset.data.shape
    model = Pred_model(
        input_size=(len(cfg.INPUT_CHANNELS), cfg.INPUT_HOURS, height, width),
        out_chans=len(cfg.OUTPUT_CHANNELS), dropout_prob=cfg.DROPOUT_RATE,
    )
    return model.to(device)


def save_checkpoint(model: Pred_model, path: Path, epoch: int, loss: float, phase: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "epoch": epoch, "validation_loss": loss, "phase": phase,},temporary_path,)
    temporary_path.replace(path)


def run_epoch(model,loader,optimizer,criterion,device,output_mean,output_std,training: bool,) -> dict[str, float]:
    """Train or validate with standardized data loss and optional PDE residuals."""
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
            physical = physical.to(device, non_blocking=True)
            prediction = model(forcing, context)
            if criterion is None:
                data_loss = masked_data_loss(prediction, target, physical[:, 0])
                losses = {"total": data_loss, "data": data_loss}
            else:
                previous = previous.to(device, non_blocking=True)
                losses = criterion(prediction, target, previous, physical, output_mean, output_std)
            if not torch.isfinite(losses["total"]).item():
                raise FloatingPointError("Training or validation produced a non-finite loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                losses["total"].backward()
                optimizer.step()
            batch_size = forcing.shape[0]
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + float(value.detach()) * batch_size
            sample_count += batch_size
    return {name: value / sample_count for name, value in totals.items()}


def train() -> None:
    phases = ("data", "physics") if cfg.USE_PHYSICS else ("data",)
    epoch_counts = {"data": cfg.EPOCHS, "physics": cfg.PHYSICS_EPOCHS}
    checkpoint = (cfg.PROJECT_ROOT / cfg.CHECKPOINT_DIR / cfg.RUN_NAME / "model_best.pth")

    set_seed(cfg.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_data = load_split("train")
    validation_data = load_split("validation")
    train_loader = DataLoader(train_data,batch_size=cfg.BATCH_SIZE,shuffle=True,num_workers=cfg.NUM_WORKERS,
        pin_memory=device.type == "cuda", generator=torch.Generator().manual_seed(cfg.SEED),)
    validation_loader = DataLoader(validation_data,batch_size=cfg.BATCH_SIZE,shuffle=False,
        num_workers=cfg.NUM_WORKERS,pin_memory=device.type == "cuda",)
    model = build_model(train_data, device)
    output_mean = torch.as_tensor(train_data.mean[list(cfg.OUTPUT_CHANNELS)], dtype=torch.float32, device=device)
    output_std = torch.as_tensor(train_data.std[list(cfg.OUTPUT_CHANNELS)], dtype=torch.float32, device=device)
    print(f"Device: {device}")
    print(f"Training windows: {len(train_data)} | validation windows: {len(validation_data)}")

    for phase in phases:
        criterion = None
        if phase == "physics":
            saved_state = torch.load(checkpoint, map_location=device)
            model.load_state_dict(saved_state["model"])
            criterion = PhysicsInformedLoss().to(device)
            print(f"Loaded checkpoint for physics fine-tuning: {checkpoint}")
        epochs = epoch_counts[phase]
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_validation_loss = math.inf
        for epoch in range(1, epochs + 1):
            training_losses = run_epoch(model, train_loader, optimizer, criterion, device, output_mean, output_std, training=True,)
            validation_losses = run_epoch(model, validation_loader, optimizer, criterion, device,output_mean, output_std, training=False,)
            scheduler.step()
            validation_loss = validation_losses["total"]
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                save_checkpoint(model, checkpoint, epoch, validation_loss, phase)
            print(
                f"{phase} epoch {epoch:03d}/{epochs}: "
                f"train={training_losses['total']:.6g}, validation={validation_loss:.6g}"
            )
    print(f"Best checkpoint: {checkpoint}")


def main() -> None:
    train()


if __name__ == "__main__":
    main()
