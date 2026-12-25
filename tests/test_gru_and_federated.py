"""Tests for GRU model, masked loss, Flower FedProx aggregation, and client isolation."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch

from ml.datasets.preprocessor import resample_to_canonical, temporal_train_val_test_split
from ml.federated.client import HydroponicFlowerClient, personalize_local_model
from ml.federated.server import run_federated_training
from ml.models.gru_model import (
    HydroponicGRU,
    compute_masked_metrics,
    load_model_bundle,
    masked_mse_loss,
    save_model_bundle,
)
from ml.models.preprocessing import FeaturePreprocessor, build_sequences


def _make_synthetic_client_dir(base_dir: Path, client_id: str, include_ph: bool) -> None:
    c_dir = base_dir / client_id
    c_dir.mkdir(parents=True, exist_ok=True)
    ts = pd.date_range("2025-01-01", periods=120, freq="15min")
    data = {
        "timestamp": ts,
        "tds_ppm": 600.0 + 40.0 * np.sin(np.linspace(0, 8, 120)),
    }
    if include_ph:
        data["ph"] = 6.2 + 0.2 * np.cos(np.linspace(0, 8, 120))
    canon = resample_to_canonical(pd.DataFrame(data), freq="15min")
    tr, va, te = temporal_train_val_test_split(canon, leakage_gap=8)
    tr.to_csv(c_dir / "train.csv", index=False)
    va.to_csv(c_dir / "val.csv", index=False)
    te.to_csv(c_dir / "test.csv", index=False)


def test_masked_mse_ignores_unobserved_targets():
    preds = torch.tensor([[[10.0, 999.0, 999.0]]])
    targets = torch.tensor([[[12.0, 0.0, 0.0]]])
    mask = torch.tensor([[[1.0, 0.0, 0.0]]])
    loss = masked_mse_loss(preds, targets, mask)
    assert torch.isclose(loss, torch.tensor(4.0))


def test_gru_persistence_and_metrics(tmp_path: Path):
    prep = FeaturePreprocessor.default(window_size=6, forecast_horizon=2)
    model = HydroponicGRU(horizon=2, hidden_size=16, num_layers=1)
    model.eval()
    x = torch.randn(4, 6, 16)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, 2, 3)

    bundle_dir = tmp_path / "bundle"
    save_model_bundle(bundle_dir, model, prep, {"version": "test_v1"})
    loaded_model, loaded_prep, meta = load_model_bundle(bundle_dir)
    assert meta["version"] == "test_v1"
    assert loaded_prep.feature_order == prep.feature_order
    with torch.no_grad():
        assert torch.allclose(out, loaded_model(x), atol=1e-5)

    yt = np.array([[[600.0, 6.2, 1.5], [610.0, 6.3, 1.6]]])
    yp = np.array([[[605.0, 6.2, 0.0], [605.0, 6.3, 0.0]]])
    ym = np.array([[[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]]])
    m = compute_masked_metrics(yt, yp, ym)
    assert m["per_target"]["tds_ppm"]["mae"] == 5.0
    assert m["per_target"]["ec_ms_cm"]["count"] == 0
    assert m["per_target"]["ec_ms_cm"]["mae"] is None


def test_federated_fedprox_isolation_and_personalization(tmp_path: Path):
    clients_dir = tmp_path / "clients"
    models_dir = tmp_path / "models"
    _make_synthetic_client_dir(clients_dir, "sim_a", include_ph=True)
    _make_synthetic_client_dir(clients_dir, "sim_b", include_ph=False)

    # Verify client fit returns only NumPy arrays and scalar metrics (no raw data)
    prep = FeaturePreprocessor.default(window_size=6, forecast_horizon=2)
    c_a = HydroponicFlowerClient("sim_a", clients_dir / "sim_a", models_dir / "clients" / "sim_a", prep, {"horizon": 2, "hidden_size": 16, "num_layers": 1})
    params = c_a.get_parameters({})
    updated, n_ex, metrics = c_a.fit(params, {"local_epochs": 1, "batch_size": 16, "proximal_mu": 0.01})
    assert isinstance(updated, list) and all(isinstance(p, np.ndarray) for p in updated)
    assert n_ex > 0
    assert "train_loss" in metrics and "raw_data" not in metrics

    # Run full Flower FedProx training
    res = run_federated_training(
        clients_data_dir=clients_dir,
        models_dir=models_dir,
        num_rounds=2,
        local_epochs=1,
        batch_size=16,
        window_size=6,
        forecast_horizon=2,
    )
    assert len(res["rounds"]) == 2
    assert (models_dir / "global" / "latest" / "weights.pt").exists()
    assert (models_dir / "global" / "latest" / "preprocessor.json").exists()

    # Personalize sim_a locally
    p_res = personalize_local_model(
        client_id="sim_a",
        clients_data_dir=clients_dir,
        global_bundle_dir=models_dir / "global" / "latest",
        clients_model_dir=models_dir / "clients",
        epochs=1,
    )
    assert p_res["client_id"] == "sim_a"
    assert (models_dir / "clients" / "sim_a" / "weights.pt").exists()
