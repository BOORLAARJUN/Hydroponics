"""PyTorch Multi-Output GRU forecasting model, masked loss, metrics, and persistence."""

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ml.datasets.schema import MODEL_INPUT_COLUMNS, TARGET_FEATURES
from ml.models.preprocessing import FeaturePreprocessor


class HydroponicGRU(nn.Module):
    """Multi-output GRU forecaster predicting future [tds_ppm, ph, ec_ms_cm] over H steps."""

    def __init__(
        self,
        input_size: int = len(MODEL_INPUT_COLUMNS),
        hidden_size: int = 64,
        num_layers: int = 2,
        horizon: int = 4,
        output_size: int = len(TARGET_FEATURES),
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.horizon = horizon
        self.output_size = output_size
        self.dropout_rate = dropout

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon * output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, window, input_size)
        out, _ = self.gru(x)
        last_hidden = self.norm(out[:, -1, :])
        flat = self.head(last_hidden)
        return flat.view(-1, self.horizon, self.output_size)

    def get_config(self) -> Dict[str, Any]:
        return {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "horizon": self.horizon,
            "output_size": self.output_size,
            "dropout": self.dropout_rate,
        }


def masked_mse_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute MSE strictly over observed target entries (mask == 1)."""
    sq_err = ((preds - targets) ** 2) * mask
    denom = mask.sum().clamp(min=1.0)
    return sq_err.sum() / denom


def fedprox_proximal_term(
    local_model: nn.Module,
    global_params: List[torch.Tensor],
) -> torch.Tensor:
    """Compute FedProx proximal penalty: 0.5 * sum(||w - w_global||^2)."""
    prox = torch.tensor(0.0, device=next(local_model.parameters()).device)
    for local_p, global_p in zip(local_model.parameters(), global_params):
        prox = prox + torch.sum((local_p - global_p.to(local_p.device)) ** 2)
    return 0.5 * prox


def compute_masked_metrics(
    y_true_phys: np.ndarray,
    y_pred_phys: np.ndarray,
    y_mask: np.ndarray,
    target_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute MAE, RMSE, and R² in physical units strictly where y_mask == 1."""
    names = target_names or list(TARGET_FEATURES)
    per_target: Dict[str, Dict[str, Optional[float]]] = {}
    all_errs: List[np.ndarray] = []

    for idx, name in enumerate(names):
        m = y_mask[..., idx] > 0.5
        if not np.any(m):
            per_target[name] = {"mae": None, "rmse": None, "r2": None, "count": 0}
            continue
        yt = y_true_phys[..., idx][m]
        yp = y_pred_phys[..., idx][m]
        err = yp - yt
        all_errs.append(err)
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        ss_res = float(np.sum(err ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-8 else None
        per_target[name] = {
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2": round(r2, 4) if r2 is not None else None,
            "count": int(m.sum()),
        }

    # Aggregate normalized or primary TDS/pH/EC summary
    valid_maes = [v["mae"] for v in per_target.values() if v["mae"] is not None]
    valid_rmses = [v["rmse"] for v in per_target.values() if v["rmse"] is not None]
    valid_r2s = [v["r2"] for v in per_target.values() if v["r2"] is not None]

    return {
        "per_target": per_target,
        "overall_mae": round(float(np.mean(valid_maes)), 4) if valid_maes else None,
        "overall_rmse": round(float(np.mean(valid_rmses)), 4) if valid_rmses else None,
        "overall_r2": round(float(np.mean(valid_r2s)), 4) if valid_r2s else None,
    }


def get_model_parameters(model: nn.Module) -> List[np.ndarray]:
    """Extract model parameters as ordered list of NumPy arrays for Flower."""
    return [val.detach().cpu().numpy() for _, val in model.state_dict().items()]


def set_model_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    """Load Flower NumPy parameter list into a PyTorch model."""
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    model.load_state_dict(state_dict, strict=True)


def save_model_bundle(
    bundle_dir: Path,
    model: HydroponicGRU,
    preprocessor: FeaturePreprocessor,
    metadata: Dict[str, Any],
) -> Path:
    """Persist model weights, preprocessor config, and version metadata together."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), bundle_dir / "weights.pt")
    preprocessor.save(bundle_dir / "preprocessor.json")
    meta_out = {**metadata, "model_config": model.get_config()}
    (bundle_dir / "metadata.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    return bundle_dir


def load_model_bundle(bundle_dir: Path) -> Tuple[HydroponicGRU, FeaturePreprocessor, Dict[str, Any]]:
    """Load model weights, preprocessor config, and version metadata from disk."""
    meta = json.loads((bundle_dir / "metadata.json").read_text(encoding="utf-8"))
    preprocessor = FeaturePreprocessor.load(bundle_dir / "preprocessor.json")
    cfg = meta["model_config"]
    model = HydroponicGRU(**cfg)
    state = torch.load(bundle_dir / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, preprocessor, meta
