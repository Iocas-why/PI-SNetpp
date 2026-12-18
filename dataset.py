"""Prepare event-separated data and expose non-overlapping typhoon boundaries."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset

import cfg


def _read_hdf5(path: Path, key: str) -> np.ndarray:
    """Read one HDF5 dataset into memory and close the file handle."""
    with h5py.File(path, "r") as source:
        if key not in source:
            raise KeyError(f"Dataset '{key}' is missing from {path.name}")
        return np.asarray(source[key], dtype=np.float32)


def _event_ranges(lengths: np.ndarray, frame_count: int) -> dict[str, tuple[int, int]]:
    """Map event identifiers to contiguous frame ranges in the source export."""
    if len(lengths) != len(cfg.ALL_EVENT_IDS):
        raise ValueError(
            "time_inum.h5 event count does not match cfg.ALL_EVENT_IDS "
            f"({len(lengths)} versus {len(cfg.ALL_EVENT_IDS)})"
        )
    if np.any(lengths <= 0) or int(lengths.sum()) != frame_count:
        raise ValueError("Event lengths do not cover the source time axis exactly")
    ranges: dict[str, tuple[int, int]] = {}
    offset = 0
    for event_id, event_length in zip(cfg.ALL_EVENT_IDS, lengths, strict=True):
        end = offset + int(event_length)
        ranges[event_id] = (offset, end)
        offset = end
    return ranges


def _training_statistics(
    raw_fields: list[np.ndarray],
    event_ids: tuple[str, ...],
    ranges: dict[str, tuple[int, int]],
    wet_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute channel-wise Z-score statistics from training events only."""
    means = np.zeros(len(raw_fields), dtype=np.float64)
    standard_deviations = np.ones(len(raw_fields), dtype=np.float64)
    for channel, field in enumerate(raw_fields):
        total = 0.0
        total_square = 0.0
        valid_count = 0
        for event_id in event_ids:
            start, end = ranges[event_id]
            values = field[:, :, start:end]
            valid = wet_mask[:, :, None] & np.isfinite(values)
            selected = np.where(valid, values, 0.0).astype(np.float64, copy=False)
            total += selected.sum(dtype=np.float64)
            total_square += np.square(selected).sum(dtype=np.float64)
            valid_count += int(valid.sum())
        if valid_count == 0:
            raise ValueError(f"No valid training values found for {cfg.CHANNEL_NAMES[channel]}")
        mean = total / valid_count
        variance = max(total_square / valid_count - mean * mean, 1e-12)
        means[channel] = mean
        standard_deviations[channel] = np.sqrt(variance)
    return means.astype(np.float32), standard_deviations.astype(np.float32)


def _select_training_events() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split the 77 pre-test events deterministically at the event level."""
    generator = np.random.default_rng(cfg.SEED)
    permutation = generator.permutation(len(cfg.TRAIN_VALIDATION_IDS))
    train_count = round(len(cfg.TRAIN_VALIDATION_IDS) * cfg.TRAIN_FRACTION)
    training_ids = tuple(cfg.TRAIN_VALIDATION_IDS[index] for index in permutation[:train_count])
    validation_ids = tuple(cfg.TRAIN_VALIDATION_IDS[index] for index in permutation[train_count:])
    return training_ids, validation_ids


def prepare_data() -> None:
    """Normalize the manuscript-defined splits and save them under data/processed."""
    raw_dir = cfg.PROJECT_ROOT / cfg.RAW_DATA_DIR
    grid_path = cfg.PROJECT_ROOT / cfg.GRID_FILE
    output_dir = cfg.PROJECT_ROOT / cfg.PROCESSED_DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    required_files = [
        raw_dir / f"{name}.h5" for name in (*cfg.CHANNEL_NAMES, *cfg.STRESS_NAMES)
    ]
    required_files.append(raw_dir / "time_inum.h5")
    missing = [path for path in required_files if not path.is_file()]
    if not grid_path.is_file():
        missing.append(grid_path)
    if missing:
        names = ", ".join(str(path.relative_to(cfg.PROJECT_ROOT)) for path in missing)
        raise FileNotFoundError(
            "Place the manuscript source data at the configured paths. Missing: " + names
        )

    with h5py.File(raw_dir / "time_inum.h5", "r") as source:
        event_lengths = np.asarray(source["i_num"], dtype=np.int64).reshape(-1)
        source_times = np.asarray(source["time"]).reshape(-1)

    raw_fields = [_read_hdf5(raw_dir / f"{name}.h5", name) for name in cfg.CHANNEL_NAMES]
    stress_fields = [_read_hdf5(raw_dir / f"{name}.h5", name) for name in cfg.STRESS_NAMES]
    grid = loadmat(grid_path)
    wet_mask = np.asarray(grid["mask"], dtype=np.float32)
    depth = np.asarray(grid["depth"], dtype=np.float32)
    longitude = np.asarray(grid["lon"], dtype=np.float32)
    latitude = np.asarray(grid["lat"], dtype=np.float32)
    if not (wet_mask.shape == depth.shape == longitude.shape == latitude.shape):
        raise ValueError("Grid mask, depth, longitude, and latitude must have equal shapes")
    if not np.isfinite(wet_mask).all() or not np.isfinite(depth[wet_mask > 0]).all():
        raise ValueError("Grid data contain invalid wet-cell values")

    frame_count = raw_fields[0].shape[-1]
    expected_shape = (*wet_mask.shape, frame_count)
    for name, field in zip(cfg.CHANNEL_NAMES, raw_fields, strict=True):
        if field.shape != expected_shape:
            raise ValueError(f"{name}.h5 has shape {field.shape}, expected {expected_shape}")
    for name, field in zip(cfg.STRESS_NAMES, stress_fields, strict=True):
        if field.shape != expected_shape:
            raise ValueError(f"{name}.h5 has shape {field.shape}, expected {expected_shape}")
    if source_times.size != frame_count:
        raise ValueError("time_inum.h5 time and data fields have different lengths")

    ranges = _event_ranges(event_lengths, frame_count)
    for event_id in (*cfg.TRAIN_VALIDATION_IDS, *cfg.TEST_IDS):
        if event_id not in ranges:
            raise ValueError(f"Manuscript event {event_id} is absent from the source index")
    train_ids, validation_ids = _select_training_events()
    means, standard_deviations = _training_statistics(
        raw_fields, train_ids, ranges, wet_mask > 0
    )
    wet_depth = depth[wet_mask > 0]
    depth_mean = np.float32(wet_depth.mean(dtype=np.float64))
    depth_std = np.float32(max(wet_depth.std(dtype=np.float64), 1e-6))

    split_ids = {
        "train": train_ids,
        "validation": validation_ids,
        "test": cfg.TEST_IDS,
    }
    split_metadata: dict[str, list[dict[str, Any]]] = {}
    for split_name, event_ids in split_ids.items():
        selected_lengths = [ranges[event_id][1] - ranges[event_id][0] for event_id in event_ids]
        selected_frames = sum(selected_lengths)
        channels, height, width = len(cfg.CHANNEL_NAMES), *wet_mask.shape
        data = np.lib.format.open_memmap(
            output_dir / f"{split_name}_data.npy",
            mode="w+",
            dtype=np.float32,
            shape=(channels, selected_frames, height, width),
        )
        stresses = np.lib.format.open_memmap(
            output_dir / f"{split_name}_stress.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(cfg.STRESS_NAMES), selected_frames, height, width),
        )
        split_times = np.empty(selected_frames, dtype=source_times.dtype)
        event_records = []
        destination = 0
        for event_id, event_length in zip(event_ids, selected_lengths, strict=True):
            source_start, source_end = ranges[event_id]
            destination_end = destination + event_length
            for channel, field in enumerate(raw_fields):
                values = field[:, :, source_start:source_end].transpose(2, 0, 1)
                valid = np.isfinite(values) & (wet_mask[None, ...] > 0)
                normalized = (values - means[channel]) / standard_deviations[channel]
                normalized = np.where(valid, normalized, 0.0)
                data[channel, destination:destination_end] = normalized.astype(np.float32)
            for channel, field in enumerate(stress_fields):
                values = field[:, :, source_start:source_end].transpose(2, 0, 1)
                valid = np.isfinite(values) & (wet_mask[None, ...] > 0)
                stresses[channel, destination:destination_end] = np.where(
                    valid, values, 0.0
                ).astype(np.float32)
            split_times[destination:destination_end] = source_times[source_start:source_end]
            event_records.append(
                {"id": event_id, "length": event_length, "offset": destination}
            )
            destination = destination_end
        data.flush()
        stresses.flush()
        del data, stresses
        np.save(output_dir / f"{split_name}_time.npy", split_times)
        split_metadata[split_name] = event_records

    np.save(output_dir / "wet_mask.npy", (wet_mask > 0).astype(np.float32))
    np.save(output_dir / "depth.npy", depth.astype(np.float32))
    np.save(output_dir / "longitude.npy", longitude.astype(np.float32))
    np.save(output_dir / "latitude.npy", latitude.astype(np.float32))
    np.savez(
        output_dir / "normalization.npz",
        mean=means,
        std=standard_deviations,
        depth_mean=depth_mean,
        depth_std=depth_std,
    )
    metadata = {
        "seed": cfg.SEED,
        "input_hours": cfg.INPUT_HOURS,
        "training_fraction": cfg.TRAIN_FRACTION,
        "channel_names": list(cfg.CHANNEL_NAMES),
        "input_channels": list(cfg.INPUT_CHANNELS),
        "output_channels": list(cfg.OUTPUT_CHANNELS),
        "splits": split_metadata,
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(
        f"Prepared {len(train_ids)} training, {len(validation_ids)} validation, "
        f"and {len(cfg.TEST_IDS)} test events in {output_dir}"
    )


class StormDataset(Dataset):
    """Generate 24-hour samples without allowing a window to cross event bounds."""

    def __init__(self, split: str, data_dir: Path | None = None) -> None:
        if split not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown data split: {split}")
        self.data_dir = data_dir or cfg.PROJECT_ROOT / cfg.PROCESSED_DATA_DIR
        metadata_path = self.data_dir / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError("Run `python dataset.py` before training or inference")
        self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.events = self.metadata["splits"][split]
        self.data = np.load(self.data_dir / f"{split}_data.npy", mmap_mode="r")
        self.stresses = np.load(self.data_dir / f"{split}_stress.npy", mmap_mode="r")
        self.mean = np.load(self.data_dir / "normalization.npz")["mean"]
        self.std = np.load(self.data_dir / "normalization.npz")["std"]
        self.wet_mask = np.load(self.data_dir / "wet_mask.npy").astype(np.float32)
        self.depth = np.load(self.data_dir / "depth.npy").astype(np.float32)
        self.longitude = np.load(self.data_dir / "longitude.npy").astype(np.float32)
        self.latitude = np.load(self.data_dir / "latitude.npy").astype(np.float32)
        normalization = np.load(self.data_dir / "normalization.npz")
        self.depth_mean = float(normalization["depth_mean"])
        self.depth_std = float(normalization["depth_std"])
        self.times = np.load(self.data_dir / f"{split}_time.npy", mmap_mode="r")

        height, width = self.wet_mask.shape
        self.x_coordinate = np.broadcast_to(
            np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None], (height, width)
        )
        self.y_coordinate = np.broadcast_to(
            np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :], (height, width)
        )
        self.depth_normalized = np.where(
            self.wet_mask > 0,
            (self.depth - self.depth_mean) / self.depth_std,
            0.0,
        ).astype(np.float32)
        self.samples: list[tuple[int, int, int]] = []
        for event_index, event in enumerate(self.events):
            start = int(event["offset"])
            length = int(event["length"])
            for local_start in range(max(length - cfg.INPUT_HOURS + 1, 0)):
                self.samples.append((event_index, start + local_start, local_start))
        if not self.samples:
            raise ValueError(f"The {split} split has no {cfg.INPUT_HOURS}-hour windows")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        event_index, start, local_start = self.samples[index]
        end = start + cfg.INPUT_HOURS
        target_index = end - 1
        event_length = int(self.events[event_index]["length"])
        time_steps = np.arange(
            local_start, local_start + cfg.INPUT_HOURS, dtype=np.float32
        ) / max(event_length - 1, 1)
        height, width = self.wet_mask.shape
        context = np.empty((4, cfg.INPUT_HOURS, height, width), dtype=np.float32)
        context[0] = self.depth_normalized[None, ...]
        context[1] = self.x_coordinate[None, ...]
        context[2] = self.y_coordinate[None, ...]
        context[3] = time_steps[:, None, None]

        forcing = np.array(
            self.data[list(cfg.INPUT_CHANNELS), start:end],
            dtype=np.float32,
            copy=True,
        ).transpose(1, 0, 2, 3)
        target = np.array(
            self.data[list(cfg.OUTPUT_CHANNELS), target_index],
            dtype=np.float32,
            copy=True,
        )
        previous = np.array(
            self.data[list(cfg.OUTPUT_CHANNELS), target_index - 1],
            dtype=np.float32,
            copy=True,
        )
        physical_forcing = np.array(
            self.data[[3, 4, 5], target_index], dtype=np.float32, copy=True
        )
        physical_forcing = (
            physical_forcing * self.std[[3, 4, 5], None, None]
            + self.mean[[3, 4, 5], None, None]
        )
        physical = np.concatenate(
            (
                self.wet_mask[None, ...],
                self.depth[None, ...],
                self.longitude[None, ...],
                self.latitude[None, ...],
                physical_forcing,
                np.array(self.stresses[:, target_index], dtype=np.float32, copy=True),
            ),
            axis=0,
        )
        target_step = local_start + cfg.INPUT_HOURS - 1
        return (
            torch.from_numpy(forcing),
            torch.from_numpy(context),
            torch.from_numpy(target),
            torch.from_numpy(previous),
            torch.from_numpy(physical),
            torch.tensor(event_index, dtype=torch.int64),
            torch.tensor(target_step, dtype=torch.int64),
        )


def load_split(split: str) -> StormDataset:
    """Construct a dataset from the prepared, repository-relative artifacts."""
    return StormDataset(split)


if __name__ == "__main__":
    prepare_data()
