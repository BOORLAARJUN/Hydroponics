"""Isolated Flower NumPyClient with FedProx proximal regularization and local personalization."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import flwr as fl
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from ml.models.gru_model import (
    HydroponicGRU,
    compute_masked_metrics,
    fedprox_proximal_term,
    get_model_parameters,
    load_model_bundle,
    masked_mse_loss,
    save_model_bundle,
    set_model_parameters,
)
from ml.models.preprocessing import FeaturePreprocessor, build_sequences

logger = logging.getLogger(__name__)


def _load_client_dataframe(client_dir: Path, split: str) -> pd.DataFrame:
    """Load only this client's local split CSV (and feedback buffer for train)."""
    path = client_dir / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Client split not found: {path}")
    df = pd.read_csv(path)
    if split == "train":
        fb_path = client_dir / "feedback_buffer.csv"
        if fb_path.exists():
            fb_df = pd.read_csv(fb_path)
            if not fb_df.empty:
                df = pd.concat([df, fb_df], ignore_index=True)
    return df


def _evaluate_model_on_arrays(
    model: HydroponicGRU,
    preprocessor: FeaturePreprocessor,
    X: np.ndarray,
    y: np.ndarray,
    y_mask: np.ndarray,
) -> Tuple[float, Dict[str, Any]]:
    if len(X) == 0:
        return 0.0, {"per_target": {}, "overall_mae": None, "overall_rmse": None, "overall_r2": None}

    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(X)
        yt = torch.from_numpy(y)
        mt = torch.from_numpy(y_mask)
        preds = model(xt)
        loss = float(masked_mse_loss(preds, yt, mt).item())

    y_true_phys = preprocessor.inverse_transform_targets(y)
    y_pred_phys = preprocessor.inverse_transform_targets(preds.numpy())
    metrics = compute_masked_metrics(y_true_phys, y_pred_phys, y_mask)
    return loss, metrics


class HydroponicFlowerClient(fl.client.NumPyClient):
    """Flower client that trains strictly on its own local partition."""

    def __init__(
        self,
        client_id: str,
        client_data_dir: Path,
        client_model_dir: Path,
        preprocessor: FeaturePreprocessor,
        model_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.client_id = client_id
        self.client_data_dir = client_data_dir
        self.client_model_dir = client_model_dir
        self.preprocessor = preprocessor

        cfg = model_config or {
            "horizon": preprocessor.forecast_horizon,
            "hidden_size": 64,
            "num_layers": 2,
            "dropout": 0.15,
        }
        self.model = HydroponicGRU(**cfg)

        train_df = _load_client_dataframe(client_data_dir, "train")
        val_df = _load_client_dataframe(client_data_dir, "val")
        test_df = _load_client_dataframe(client_data_dir, "test")

        self.X_train, self.y_train, self.m_train = build_sequences(train_df, preprocessor)
        self.X_val, self.y_val, self.m_val = build_sequences(val_df, preprocessor)
        self.X_test, self.y_test, self.m_test = build_sequences(test_df, preprocessor)

    def get_parameters(self, config: Dict[str, Any]) -> List[np.ndarray]:
        return get_model_parameters(self.model)

    def fit(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any],
    ) -> Tuple[List[np.ndarray], int, Dict[str, Any]]:
        set_model_parameters(self.model, parameters)
        global_params = [p.detach().clone() for p in self.model.parameters()]

        local_epochs = int(config.get("local_epochs", 3))
        batch_size = int(config.get("batch_size", 32))
        lr = float(config.get("learning_rate", 1e-3))
        mu = float(config.get("proximal_mu", 0.01))

        if len(self.X_train) == 0:
            return get_model_parameters(self.model), 0, {"client_id": self.client_id, "train_loss": 0.0}

        ds = TensorDataset(
            torch.from_numpy(self.X_train),
            torch.from_numpy(self.y_train),
            torch.from_numpy(self.m_train),
        )
        loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)

        self.model.train()
        last_loss = 0.0
        for _ in range(local_epochs):
            epoch_losses = []
            for xb, yb, mb in loader:
                optimizer.zero_grad()
                preds = self.model(xb)
                loss = masked_mse_loss(preds, yb, mb)
                if mu > 0.0:
                    loss = loss + mu * fedprox_proximal_term(self.model, global_params)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=5.0)
                optimizer.step()
                epoch_losses.append(float(loss.item()))
            last_loss = float(np.mean(epoch_losses)) if epoch_losses else 0.0

        val_loss, val_metrics = _evaluate_model_on_arrays(
            self.model, self.preprocessor, self.X_val, self.y_val, self.m_val
        )

        # Persist local model snapshot
        save_model_bundle(
            self.client_model_dir,
            self.model,
            self.preprocessor,
            {
                "client_id": self.client_id,
                "model_type": "federated_local",
                "train_samples": int(len(self.X_train)),
                "val_loss": val_loss,
                "val_metrics": val_metrics,
            },
        )

        metrics_out: Dict[str, Any] = {
            "client_id": self.client_id,
            "train_loss": round(last_loss, 6),
            "val_loss": round(val_loss, 6),
        }
        if val_metrics["overall_mae"] is not None:
            metrics_out["val_mae"] = val_metrics["overall_mae"]
        if val_metrics["overall_rmse"] is not None:
            metrics_out["val_rmse"] = val_metrics["overall_rmse"]
        if val_metrics["overall_r2"] is not None:
            metrics_out["val_r2"] = val_metrics["overall_r2"]

        return get_model_parameters(self.model), int(len(self.X_train)), metrics_out

    def evaluate(
        self,
        parameters: List[np.ndarray],
        config: Dict[str, Any],
    ) -> Tuple[float, int, Dict[str, Any]]:
        set_model_parameters(self.model, parameters)
        split = str(config.get("split", "test"))
        if split == "val":
            X, y, m = self.X_val, self.y_val, self.m_val
        else:
            X, y, m = self.X_test, self.y_test, self.m_test

        loss, metrics = _evaluate_model_on_arrays(self.model, self.preprocessor, X, y, m)
        flat_metrics: Dict[str, Any] = {
            "client_id": self.client_id,
            "split": split,
            "metrics_json": json.dumps(metrics),
        }
        if metrics["overall_mae"] is not None:
            flat_metrics["mae"] = metrics["overall_mae"]
        if metrics["overall_rmse"] is not None:
            flat_metrics["rmse"] = metrics["overall_rmse"]
        if metrics["overall_r2"] is not None:
            flat_metrics["r2"] = metrics["overall_r2"]

        return float(loss), int(len(X)), flat_metrics


def personalize_local_model(
    client_id: str,
    clients_data_dir: Path,
    global_bundle_dir: Path,
    clients_model_dir: Path,
    epochs: int = 3,
    batch_size: int = 32,
    learning_rate: float = 5e-4,
    proximal_mu: float = 0.01,
) -> Dict[str, Any]:
    """Fine-tune the latest global model locally for client-specific personalization."""
    model, preprocessor, global_meta = load_model_bundle(global_bundle_dir)
    global_params = [p.detach().clone() for p in model.parameters()]

    c_data_dir = clients_data_dir / client_id
    train_df = _load_client_dataframe(c_data_dir, "train")
    val_df = _load_client_dataframe(c_data_dir, "val")
    test_df = _load_client_dataframe(c_data_dir, "test")

    X_train, y_train, m_train = build_sequences(train_df, preprocessor)
    X_val, y_val, m_val = build_sequences(val_df, preprocessor)
    X_test, y_test, m_test = build_sequences(test_df, preprocessor)

    if len(X_train) > 0:
        ds = TensorDataset(
            torch.from_numpy(X_train),
            torch.from_numpy(y_train),
            torch.from_numpy(m_train),
        )
        loader = DataLoader(ds, batch_size=min(batch_size, len(ds)), shuffle=True)
        opt = torch.optim.Adam(model.parameters(), lr=learning_rate)
        model.train()
        for _ in range(epochs):
            for xb, yb, mb in loader:
                opt.zero_grad()
                preds = model(xb)
                loss = masked_mse_loss(preds, yb, mb)
                if proximal_mu > 0:
                    loss = loss + proximal_mu * fedprox_proximal_term(model, global_params)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                opt.step()

    val_loss, val_metrics = _evaluate_model_on_arrays(model, preprocessor, X_val, y_val, m_val)
    test_loss, test_metrics = _evaluate_model_on_arrays(model, preprocessor, X_test, y_test, m_test)

    out_dir = clients_model_dir / client_id
    save_model_bundle(
        out_dir,
        model,
        preprocessor,
        {
            "client_id": client_id,
            "model_type": "personalized_local",
            "base_global_version": global_meta.get("version"),
            "train_samples": int(len(X_train)),
            "val_loss": val_loss,
            "val_metrics": val_metrics,
            "test_loss": test_loss,
            "test_metrics": test_metrics,
        },
    )
    return {
        "client_id": client_id,
        "base_global_version": global_meta.get("version"),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
