"""Evaluate Stage 2 predictions with the manuscript RMSE, MAE, and PCC metrics."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.io import savemat
from torch.utils.data import DataLoader
from tqdm import tqdm

import cfg
from dataset import load_split
from models.unet_plus import Pred_model


def regression_metrics(
    prediction: np.ndarray, target: np.ndarray, valid_mask: np.ndarray
) -> dict[str, float | None]:
    """Calculate RMSE, MAE, and Pearson correlation over selected samples."""
    valid = np.broadcast_to(valid_mask, prediction.shape)
    valid = valid & np.isfinite(prediction) & np.isfinite(target)
    predicted = np.asarray(prediction[valid], dtype=np.float64)
    observed = np.asarray(target[valid], dtype=np.float64)
    if observed.size == 0:
        return {"rmse_m": None, "mae_m": None, "pcc": None}
    error = predicted - observed
    predicted_centered = predicted - predicted.mean()
    observed_centered = observed - observed.mean()
    denominator = np.sqrt(np.sum(predicted_centered**2) * np.sum(observed_centered**2))
    correlation = (
        float(np.sum(predicted_centered * observed_centered) / denominator)
        if denominator > 1e-12
        else None
    )
    return {
        "rmse_m": float(np.sqrt(np.mean(error**2))),
        "mae_m": float(np.mean(np.abs(error))),
        "pcc": correlation,
    }


def build_model(dataset, device: torch.device) -> Pred_model:
    """Instantiate the Stage 2 architecture for the prepared grid."""
    _, _, height, width = dataset.data.shape
    model = Pred_model(
        input_size=(len(cfg.INPUT_CHANNELS), cfg.INPUT_HOURS, height, width),
        out_chans=len(cfg.OUTPUT_CHANNELS),
        dropout_prob=cfg.DROPOUT_RATE,
    )
    return model.to(device)


def main() -> None:
    """Run inference, save fields, and report full-domain and peak statistics."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_data = load_split("test")
    loader = DataLoader(
        test_data,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )
    model = build_model(test_data, device)
    checkpoint = (
        cfg.PROJECT_ROOT
        / cfg.CHECKPOINT_DIR
        / f"seed-{cfg.SEED}"
        / "stage2"
        / "model_best.pth"
    )
    if not checkpoint.is_file():
        raise FileNotFoundError("Run `python tr_stage2.py` before inference")
    saved_state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(saved_state["model"])
    model.eval()

    predicted_batches = []
    observed_batches = []
    event_batches = []
    step_batches = []
    with torch.no_grad():
        for forcing, context, target, _, _, event_index, target_step in tqdm(
            loader, desc="test inference"
        ):
            prediction = model(
                forcing.to(device, non_blocking=True),
                context.to(device, non_blocking=True),
            )
            predicted_batches.append(prediction.cpu().numpy())
            observed_batches.append(target.numpy())
            event_batches.append(event_index.numpy())
            step_batches.append(target_step.numpy())

    predicted_normalized = np.concatenate(predicted_batches, axis=0)
    observed_normalized = np.concatenate(observed_batches, axis=0)
    test_event_indices = np.concatenate(event_batches)
    target_steps = np.concatenate(step_batches)
    normalization = np.load(test_data.data_dir / "normalization.npz")
    output_mean = normalization["mean"][list(cfg.OUTPUT_CHANNELS)]
    output_std = normalization["std"][list(cfg.OUTPUT_CHANNELS)]
    predicted = predicted_normalized * output_std[None, :, None, None] + output_mean[None, :, None, None]
    observed = observed_normalized * output_std[None, :, None, None] + output_mean[None, :, None, None]

    wet_mask = test_data.wet_mask > 0
    event_metrics: dict[str, dict] = {}
    output_fields: dict[str, np.ndarray] = {}
    all_predictions = []
    all_observations = []
    peak_predictions = []
    peak_observations = []
    bin_samples: dict[str, tuple[list[np.ndarray], list[np.ndarray]]] = {
        "moderate_0.5_to_1.0_m": ([], []),
        "severe_1.0_to_1.5_m": ([], []),
        "extreme_at_least_1.5_m": ([], []),
    }
    cursor = 0
    for event_index, event in enumerate(test_data.events):
        event_id = event["id"]
        event_length = int(event["length"])
        sample_count = event_length - cfg.INPUT_HOURS + 1
        event_prediction = predicted[cursor : cursor + sample_count, 0]
        event_observation = observed[cursor : cursor + sample_count, 0]
        event_indices = test_event_indices[cursor : cursor + sample_count]
        event_steps = target_steps[cursor : cursor + sample_count]
        if not np.all(event_indices == event_index):
            raise ValueError(f"Test samples are not contiguous for event {event_id}")
        expected_steps = np.arange(cfg.INPUT_HOURS - 1, event_length)
        if not np.array_equal(event_steps, expected_steps):
            raise ValueError(f"Test time indices do not match event {event_id}")
        event_times = np.asarray(
            test_data.times[int(event["offset"]) + cfg.INPUT_HOURS - 1 : int(event["offset"]) + event_length]
        )
        event_peak_prediction = np.max(event_prediction, axis=0)
        event_peak_observation = np.max(event_observation, axis=0)
        peak_valid = wet_mask & np.isfinite(event_peak_prediction) & np.isfinite(event_peak_observation)
        event_metrics[event_id] = {
            "domain_time_series": regression_metrics(
                event_prediction, event_observation, wet_mask[None, ...]
            ),
            "spatial_peak": regression_metrics(
                event_peak_prediction, event_peak_observation, wet_mask
            ),
        }
        thresholds = (
            ("moderate_0.5_to_1.0_m", (event_peak_observation >= 0.5) & (event_peak_observation < 1.0)),
            ("severe_1.0_to_1.5_m", (event_peak_observation >= 1.0) & (event_peak_observation < 1.5)),
            ("extreme_at_least_1.5_m", event_peak_observation >= 1.5),
        )
        event_metrics[event_id]["spatial_peak_by_surge_bin"] = {}
        for name, selected in thresholds:
            selected = selected & peak_valid
            event_metrics[event_id]["spatial_peak_by_surge_bin"][name] = regression_metrics(
                event_peak_prediction, event_peak_observation, selected
            )
            bin_samples[name][0].append(event_peak_prediction[selected])
            bin_samples[name][1].append(event_peak_observation[selected])
        output_fields[f"pred_{event_id}"] = event_prediction.transpose(1, 2, 0)
        output_fields[f"true_{event_id}"] = event_observation.transpose(1, 2, 0)
        output_fields[f"time_{event_id}"] = event_times
        all_predictions.append(event_prediction)
        all_observations.append(event_observation)
        peak_predictions.append(event_peak_prediction[wet_mask])
        peak_observations.append(event_peak_observation[wet_mask])
        cursor += sample_count

    all_prediction_values = np.concatenate([values.reshape(-1) for values in all_predictions])
    all_observation_values = np.concatenate([values.reshape(-1) for values in all_observations])
    overall_metrics = regression_metrics(
        all_prediction_values, all_observation_values, np.ones(all_prediction_values.shape, dtype=bool)
    )
    pooled_peak_prediction = np.concatenate(peak_predictions)
    pooled_peak_observation = np.concatenate(peak_observations)
    pooled_peak_metrics = regression_metrics(
        pooled_peak_prediction,
        pooled_peak_observation,
        np.ones(pooled_peak_prediction.shape, dtype=bool),
    )
    pooled_bins = {
        name: regression_metrics(
            np.concatenate(predictions),
            np.concatenate(observations),
            np.ones(sum(array.size for array in observations), dtype=bool),
        )
        if observations and sum(array.size for array in observations) > 0
        else {"rmse_m": None, "mae_m": None, "pcc": None}
        for name, (predictions, observations) in bin_samples.items()
    }
    results = {
        "overall_domain_time_series": overall_metrics,
        "pooled_spatial_peak": pooled_peak_metrics,
        "pooled_spatial_peak_by_surge_bin": pooled_bins,
        "events": event_metrics,
    }
    output_dir = (
        cfg.PROJECT_ROOT / cfg.OUTPUT_DIR / f"seed-{cfg.SEED}" / "test"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    savemat(output_dir / "predictions.mat", output_fields, do_compression=True)
    (output_dir / "metrics.json").write_text(
        json.dumps(results, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(json.dumps(results["overall_domain_time_series"], indent=2))
    print(json.dumps(results["pooled_spatial_peak"], indent=2))
    print(f"Saved predictions and metrics to {output_dir}")


if __name__ == "__main__":
    main()
