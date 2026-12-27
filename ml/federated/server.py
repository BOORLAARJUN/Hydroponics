"""Flower FedProx federated aggregation server and round orchestrator."""

import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import flwr as fl
import numpy as np
import torch
from flwr.common import (
    EvaluateIns,
    FitIns,
    Parameters,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.strategy import FedProx

from ml.federated.client import HydroponicFlowerClient
from ml.models.gru_model import (
    HydroponicGRU,
    get_model_parameters,
    save_model_bundle,
    set_model_parameters,
)
from ml.models.preprocessing import FeaturePreprocessor, compute_global_scaler_stats

logger = logging.getLogger(__name__)


def run_federated_training(
    clients_data_dir: Path,
    models_dir: Path,
    client_ids: Optional[List[str]] = None,
    num_rounds: int = 5,
    local_epochs: int = 3,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    proximal_mu: float = 0.01,
    fraction_fit: float = 1.0,
    window_size: int = 12,
    forecast_horizon: int = 4,
    random_seed: Optional[int] = None,
    on_round_complete: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Execute Flower FedProx federated learning across isolated simulated clients.

    Uses Flower's `FedProx` strategy for parameter aggregation without ever moving
    raw client datasets to the central server.
    """
    if client_ids is None:
        candidates = [p for p in clients_data_dir.iterdir() if p.is_dir() and (p / "train.csv").exists()]
        managed_metadata = []
        for path in candidates:
            meta_path = path / "metadata.json"
            if meta_path.is_file():
                try:
                    managed_metadata.append(json.loads(meta_path.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    continue
        if any("federated_active" in meta for meta in managed_metadata):
            client_ids = sorted(
                meta["client_id"] for meta in managed_metadata
                if meta.get("federated_active") is True
                and (clients_data_dir / meta["client_id"] / "train.csv").is_file()
            )
        else:
            # Lightweight synthetic test clients have no metadata manifest.
            client_ids = sorted(path.name for path in candidates)
    if len(client_ids) < 2:
        raise ValueError(f"At least 2 clients required for federated training; found {client_ids}")

    if random_seed is not None:
        random.seed(random_seed)
        np.random.seed(random_seed)
        torch.manual_seed(random_seed)

    # Compute global scaler via sufficient statistics (counts, sums, sum_sqs) — no raw rows shared
    train_paths = [clients_data_dir / cid / "train.csv" for cid in client_ids]
    preprocessor = compute_global_scaler_stats(
        train_paths, window_size=window_size, forecast_horizon=forecast_horizon
    )

    model_cfg = {
        "horizon": forecast_horizon,
        "hidden_size": 64,
        "num_layers": 2,
        "dropout": 0.15,
    }
    global_model = HydroponicGRU(**model_cfg)
    initial_params: Parameters = ndarrays_to_parameters(get_model_parameters(global_model))

    # Instantiate isolated Flower clients
    clients_model_dir = models_dir / "clients"
    global_models_dir = models_dir / "global"
    clients_model_dir.mkdir(parents=True, exist_ok=True)
    global_models_dir.mkdir(parents=True, exist_ok=True)

    clients: Dict[str, HydroponicFlowerClient] = {
        cid: HydroponicFlowerClient(
            client_id=cid,
            client_data_dir=clients_data_dir / cid,
            client_model_dir=clients_model_dir / cid,
            preprocessor=preprocessor,
            model_config=model_cfg,
        )
        for cid in client_ids
    }

    strategy = FedProx(
        fraction_fit=fraction_fit,
        fraction_evaluate=1.0,
        min_fit_clients=max(2, int(len(client_ids) * fraction_fit)),
        min_evaluate_clients=len(client_ids),
        min_available_clients=len(client_ids),
        proximal_mu=proximal_mu,
        initial_parameters=initial_params,
    )

    current_params = initial_params
    round_history: List[Dict[str, Any]] = []
    run_id = datetime.now(timezone.utc).strftime("fl_%Y%m%d_%H%M%S")

    for server_round in range(1, num_rounds + 1):
        # Select participating clients (deterministic/cyclic if fraction_fit < 1.0)
        num_select = max(2, int(round(len(client_ids) * fraction_fit)))
        selected_ids = client_ids[:num_select]

        fit_config = {
            "server_round": server_round,
            "local_epochs": local_epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "proximal_mu": proximal_mu,
        }

        # 1. Distribute global parameters & execute local training on each selected client
        fit_results = []
        client_train_metrics: Dict[str, Any] = {}
        current_ndarrays = parameters_to_ndarrays(current_params)

        for cid in selected_ids:
            client = clients[cid]
            updated_ndarrays, num_examples, c_metrics = client.fit(current_ndarrays, fit_config)
            client_train_metrics[cid] = c_metrics
            fit_res = fl.common.FitRes(
                status=fl.common.Status(code=fl.common.Code.OK, message="OK"),
                parameters=ndarrays_to_parameters(updated_ndarrays),
                num_examples=num_examples,
                metrics=c_metrics,
            )
            fit_results.append((cid, fit_res))

        # 2. Aggregate local updates via Flower FedProx strategy
        # Flower's aggregate_fit expects List[Tuple[ClientProxy, FitRes]]; ClientProxy is only used as key
        aggregated_params, _ = strategy.aggregate_fit(
            server_round=server_round,
            results=fit_results,  # type: ignore[arg-type]
            failures=[],
        )
        if aggregated_params is None:
            raise RuntimeError(f"FedProx aggregation returned None on round {server_round}")
        current_params = aggregated_params
        agg_ndarrays = parameters_to_ndarrays(current_params)
        set_model_parameters(global_model, agg_ndarrays)

        # 3. Evaluate aggregated global model across all clients' held-out test partitions
        eval_losses = []
        eval_weights = []
        client_eval_metrics: Dict[str, Any] = {}

        for cid, client in clients.items():
            loss, n_eval, e_metrics = client.evaluate(agg_ndarrays, {"split": "test"})
            parsed = json.loads(e_metrics.get("metrics_json", "{}"))
            client_eval_metrics[cid] = {
                "test_loss": round(loss, 6),
                "test_samples": n_eval,
                **parsed,
            }
            if n_eval > 0:
                eval_losses.append(loss * n_eval)
                eval_weights.append(n_eval)

        global_test_loss = sum(eval_losses) / max(sum(eval_weights), 1)
        valid_maes = [m["overall_mae"] for m in client_eval_metrics.values() if m.get("overall_mae") is not None]
        valid_rmses = [m["overall_rmse"] for m in client_eval_metrics.values() if m.get("overall_rmse") is not None]
        valid_r2s = [m["overall_r2"] for m in client_eval_metrics.values() if m.get("overall_r2") is not None]

        version_tag = f"{run_id}_r{server_round}"
        round_summary = {
            "run_id": run_id,
            "round": server_round,
            "version": version_tag,
            "participating_clients": selected_ids,
            "global_test_loss": round(float(global_test_loss), 6),
            "global_mae": round(float(sum(valid_maes) / len(valid_maes)), 4) if valid_maes else None,
            "global_rmse": round(float(sum(valid_rmses) / len(valid_rmses)), 4) if valid_rmses else None,
            "global_r2": round(float(sum(valid_r2s) / len(valid_r2s)), 4) if valid_r2s else None,
            "client_train_metrics": client_train_metrics,
            "client_eval_metrics": client_eval_metrics,
            "hyperparams": {
                "local_epochs": local_epochs,
                "batch_size": batch_size,
                "learning_rate": learning_rate,
                "proximal_mu": proximal_mu,
                "fraction_fit": fraction_fit,
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        round_history.append(round_summary)

        # 4. Persist versioned global model + update 'latest'
        version_dir = global_models_dir / version_tag
        save_model_bundle(version_dir, global_model, preprocessor, round_summary)
        latest_dir = global_models_dir / "latest"
        # Update files in place. Removing/replacing this directory recursively can
        # fail for OneDrive/cloud-backed folders and can leave a partial bundle.
        save_model_bundle(latest_dir, global_model, preprocessor, round_summary)

        if on_round_complete:
            on_round_complete(round_summary)

        logger.info(
            "FL Round %d/%d | global_test_loss=%.4f | global_mae=%s | global_rmse=%s",
            server_round,
            num_rounds,
            global_test_loss,
            round_summary["global_mae"],
            round_summary["global_rmse"],
        )

    return {
        "run_id": run_id,
        "num_rounds": num_rounds,
        "latest_version": round_history[-1]["version"],
        "rounds": round_history,
    }
