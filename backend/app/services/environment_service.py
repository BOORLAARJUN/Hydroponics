"""Inference for the IoT4Lettuce environmental GRU bundle."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml.models.environmental_gru import ENV_TARGETS, load_environment_bundle
from scripts.train_iot4lettuce_environmental_gru import load_streams


def forecast_environment(data_root: Path, bundle_dir: Path, stream: str) -> dict[str, Any]:
    if not (bundle_dir / "metadata.json").is_file() or not (bundle_dir / "weights.pt").is_file():
        raise FileNotFoundError("IoT4Lettuce environmental GRU bundle is not trained.")
    streams = load_streams(data_root)
    if stream not in streams:
        raise ValueError(f"Unknown climate stream '{stream}'. Choose from {sorted(streams)}.")
    frame = streams[stream]
    if len(frame) < 12:
        raise ValueError(f"Climate stream '{stream}' has fewer than 12 hourly rows.")
    model, meta = load_environment_bundle(bundle_dir)
    means = np.asarray(meta["means"], dtype=np.float32)
    stds = np.asarray(meta["stds"], dtype=np.float32)
    values = frame[ENV_TARGETS].tail(12).to_numpy(dtype=np.float32)
    mask = np.isfinite(values).astype(np.float32)
    normalized = np.where(mask > 0, (np.nan_to_num(values) - means) / stds, 0.0)
    x = np.concatenate([normalized, mask], axis=1).astype(np.float32)[None, :, :]
    with torch.no_grad():
        prediction = model(torch.from_numpy(x)).numpy()[0] * stds + means
    available = [ENV_TARGETS[i] for i in range(3) if mask[:, i].sum() > 0]
    last = frame.index[-1]
    predictions = []
    for step, row in enumerate(prediction, start=1):
        predictions.append({
            "step": step,
            "timestamp": (last + timedelta(hours=step)).isoformat(),
            "temperature_c": round(float(row[0]), 3) if "temperature_c" in available else None,
            "humidity_pct": round(float(row[1]), 3) if "humidity_pct" in available else None,
            "par_umol_m2_s": round(max(0.0, float(row[2])), 3) if "par_umol_m2_s" in available else None,
        })
    last_values = frame.iloc[-1]
    current = {name: (float(last_values[name]) if np.isfinite(last_values[name]) else None)
               for name in ENV_TARGETS}
    return {
        "stream": stream,
        "model_type": "federated_simulation_gru",
        "model_version": f"iot4lettuce-seed-{meta['seed']}-round-{meta['selected_round']}",
        "training_dataset": "IoT4Lettuce 03_Climate",
        "window_hours": 12,
        "horizon_hours": 4,
        "available_targets": available,
        "last_timestamp": last.isoformat(),
        "current_observation": current,
        "predictions": predictions,
        "note": "Environmental forecast only; it is not used as a nutrient dosing recommendation.",
    }
