from __future__ import annotations

import numpy as np
import torch
from scipy.io import savemat
from torch.utils.data import DataLoader
from tqdm import tqdm

import cfg
from dataset import load_split
from models.SNetpp import Pred_model


def build_model(dataset, device: torch.device) -> Pred_model:
    _, _, height, width = dataset.data.shape
    model = Pred_model(
        input_size=(len(cfg.INPUT_CHANNELS), cfg.INPUT_HOURS, height, width),
        out_chans=len(cfg.OUTPUT_CHANNELS), dropout_prob=cfg.DROPOUT_RATE,
    )
    return model.to(device)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_data = load_split("test")
    loader = DataLoader(test_data,batch_size=cfg.BATCH_SIZE,shuffle=False,num_workers=cfg.NUM_WORKERS,pin_memory=device.type == "cuda",)
    model = build_model(test_data, device)
    checkpoint = (cfg.PROJECT_ROOT / cfg.CHECKPOINT_DIR / f"seed-{cfg.SEED}" / "stage2" / "model_best.pth")
    if not checkpoint.is_file():
        raise FileNotFoundError("Run `python tr_stage2.py` before inference")
    saved_state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(saved_state["model"])
    model.eval()

    surge_channel = list(cfg.OUTPUT_CHANNELS).index(0)
    predictions, observations, event_batches, step_batches = [], [], [], []
    with torch.no_grad():
        for forcing, context, target, _, _, event_index, target_step in tqdm(loader, desc="test inference"):
            prediction = model(forcing.to(device, non_blocking=True),context.to(device, non_blocking=True),)
            predictions.append(prediction[:, surge_channel].cpu().numpy())
            observations.append(target[:, surge_channel].numpy())
            event_batches.append(event_index.numpy())
            step_batches.append(target_step.numpy())

    surge_mean, surge_std = test_data.mean[0], test_data.std[0]
    predict = np.concatenate(predictions, axis=0) * surge_std + surge_mean
    testout = np.concatenate(observations, axis=0) * surge_std + surge_mean
    event_indices = np.concatenate(event_batches)
    target_steps = np.concatenate(step_batches)

    event_count = len(test_data.events)
    i_num = np.bincount(event_indices, minlength=event_count)
    predict_max = np.empty((*predict.shape[1:], event_count), dtype=predict.dtype)
    testout_max = np.empty_like(predict_max)
    time = []
    cursor = 0
    for event_index, event in enumerate(test_data.events):
        end = cursor + int(i_num[event_index])
        steps = target_steps[cursor:end]
        expected_steps = np.arange(cfg.INPUT_HOURS - 1, int(event["length"]))
        if steps.size == 0 or not np.array_equal(steps, expected_steps):
            raise ValueError(f"Incomplete test windows for event {event['id']}")
        if not np.all(event_indices[cursor:end] == event_index):
            raise ValueError(f"Test samples are out of order for event {event['id']}")
        predict_max[:, :, event_index] = predict[cursor:end].max(axis=0)
        testout_max[:, :, event_index] = testout[cursor:end].max(axis=0)
        time.append(np.asarray(test_data.times[int(event["offset"]) + steps]))
        cursor = end

    output_dir = cfg.PROJECT_ROOT / cfg.OUTPUT_DIR / f"seed-{cfg.SEED}" / "test"
    output_dir.mkdir(parents=True, exist_ok=True)
    savemat(output_dir / "predict.mat", {"predict": predict.transpose(1, 2, 0)})
    savemat(output_dir / "testout.mat", {"testout": testout.transpose(1, 2, 0)})
    savemat(output_dir / "predict_max.mat", {"predict_max": predict_max})
    savemat(output_dir / "testout_max.mat", {"testout_max": testout_max})
    savemat(output_dir / "i_num.mat", {"i_num": i_num})
    savemat(output_dir / "time.mat", {"time": np.concatenate(time)})
    print(f"Saved test results to {output_dir}")


if __name__ == "__main__":
    main()
