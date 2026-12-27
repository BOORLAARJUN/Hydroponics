"""Masked multi-output GRU for IoT4Lettuce environmental forecasting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ENV_TARGETS = ["temperature_c", "humidity_pct", "par_umol_m2_s"]
ENV_MASKS = ["has_temperature", "has_humidity", "has_par"]
ENV_MEANS_DEFAULT = [22.0, 60.0, 100.0]
ENV_STDS_DEFAULT = [8.0, 20.0, 150.0]


class EnvironmentalGRU(nn.Module):
    """GRU that maps 12 hourly readings and availability masks to four hours."""

    def __init__(self, input_size: int = 6, hidden_size: int = 64,
                 num_layers: int = 2, horizon: int = 4, dropout: float = 0.15):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.horizon = horizon
        self.dropout_rate = dropout
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(nn.Linear(hidden_size, hidden_size), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden_size, horizon * 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z, _ = self.gru(x)
        return self.head(self.norm(z[:, -1])).view(-1, self.horizon, 3)

    def get_config(self) -> dict[str, Any]:
        return {"input_size": self.input_size, "hidden_size": self.hidden_size,
                "num_layers": self.num_layers, "horizon": self.horizon,
                "dropout": self.dropout_rate}


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (((pred - target) ** 2) * mask).sum() / mask.sum().clamp(min=1.0)


def normalize_values(values: np.ndarray, means: np.ndarray, stds: np.ndarray) -> np.ndarray:
    return ((values - means) / np.maximum(stds, 1e-6)).astype(np.float32)


def save_environment_bundle(path: Path, model: EnvironmentalGRU, means: np.ndarray,
                            stds: np.ndarray, metadata: dict[str, Any]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "weights.pt")
    (path / "metadata.json").write_text(json.dumps({
        **metadata, "model_config": model.get_config(), "target_order": ENV_TARGETS,
        "means": means.tolist(), "stds": stds.tolist(), "window_hours": 12,
        "forecast_horizon_hours": model.horizon,
    }, indent=2), encoding="utf-8")


def load_environment_bundle(path: Path) -> tuple[EnvironmentalGRU, dict[str, Any]]:
    meta = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    model = EnvironmentalGRU(**meta["model_config"])
    model.load_state_dict(torch.load(path / "weights.pt", map_location="cpu", weights_only=True))
    model.eval()
    return model, meta
