"""Prepare three dataset-level clients and train/evaluate the nutrient global GRU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ml.datasets.preprocessor import prepare_client_partitions
from ml.federated.server import run_federated_training
from ml.datasets.schema import CANONICAL_FEATURES, MASK_FEATURES

ROOT = Path(__file__).resolve().parents[1]
CLIENT_IDS = ["client_aquaponic", "client_hydroponic_tds", "client_hydrogrownet"]


def metric_mean_sd(rows: list[dict[str, Any]], metric: str) -> tuple[float | None, float | None]:
    vals = [row[metric] for row in rows if row.get(metric) is not None]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def run(data_dir: Path, models_dir: Path, report_path: Path, seeds: list[int],
        rounds: int, local_epochs: int) -> dict[str, Any]:
    torch.set_num_threads(1)
    clients_dir = data_dir / "clients"
    partition_summary = prepare_client_partitions(
        raw_dir=data_dir / "raw", clients_dir=clients_dir,
        freq="15min", window_size=12, forecast_horizon=4,
    )
    if sorted(partition_summary) != sorted(CLIENT_IDS):
        raise RuntimeError(f"Expected exactly three active dataset clients; got {sorted(partition_summary)}")

    seed_runs = []
    for seed in seeds:
        result = run_federated_training(
            clients_data_dir=clients_dir,
            models_dir=models_dir,
            num_rounds=rounds,
            local_epochs=local_epochs,
            batch_size=32,
            learning_rate=1e-3,
            proximal_mu=0.01,
            fraction_fit=1.0,
            window_size=12,
            forecast_horizon=4,
            random_seed=seed,
        )
        last_round = result["rounds"][-1]
        if sorted(last_round["participating_clients"]) != sorted(CLIENT_IDS):
            raise RuntimeError(
                "Federated server selected an unexpected client set: "
                f"{last_round['participating_clients']}"
            )
        seed_runs.append({
            "seed": seed,
            "run_id": result["run_id"],
            "latest_version": result["latest_version"],
            "rounds": result["rounds"],
            "final_round_client_test_metrics": last_round["client_eval_metrics"],
        })

    per_client_target = {}
    for cid in CLIENT_IDS:
        per_client_target[cid] = {}
        for target in ("tds_ppm", "ph", "ec_ms_cm"):
            rows = []
            for seed_run in seed_runs:
                metrics = seed_run["final_round_client_test_metrics"][cid]["per_target"][target]
                if metrics.get("count", 0):
                    rows.append(metrics)
            if rows:
                summary = {"count_per_seed": rows[0]["count"], "n_seeds": len(rows)}
                for key in ("mae", "rmse", "r2"):
                    mean, sd = metric_mean_sd(rows, key)
                    summary[key] = mean
                    summary[f"{key}_sd"] = sd
                per_client_target[cid][target] = summary

    report = {
        "experiment": "Three dataset-level simulated clients, global nutrient GRU, FedProx",
        "datasets": {
            cid: {
                "dataset_key": partition_summary[cid]["dataset_key"],
                "dataset_doi": partition_summary[cid]["dataset_doi"],
                "crop_type": partition_summary[cid]["crop_type"],
                "rows": {k: partition_summary[cid][k] for k in ("total_rows", "train_rows", "val_rows", "test_rows")},
                "observed_features": partition_summary[cid]["observed_features"],
                "vision_features_included": partition_summary[cid].get("vision_features_included", False),
                "resample_freq": partition_summary[cid]["resample_freq"],
            }
            for cid in CLIENT_IDS
        },
        "model": {"architecture": "2-layer multi-output GRU", "hidden_size": 64,
                  "dropout": 0.15, "input_channels": len(CANONICAL_FEATURES) + len(MASK_FEATURES),
                  "input_features": CANONICAL_FEATURES, "outputs": ["TDS", "pH", "EC"],
                  "input_window_steps": 12, "forecast_horizon_steps": 4,
                  "step_minutes": 15},
        "training": {"strategy": "FedProx", "rounds": rounds, "local_epochs": local_epochs,
                     "batch_size": 32, "learning_rate": 0.001, "proximal_mu": 0.01,
                     "fraction_fit": 1.0, "seeds": seeds,
                     "client_ids": CLIENT_IDS},
        "test_protocol": "Chronological client-local holdouts; final communication-round global model; metrics in each target's physical unit.",
        "per_client_per_target_test_mean_sd_across_seeds": per_client_target,
        "seed_runs": seed_runs,
        "global_checkpoint": "models/global/latest",
        "local_checkpoints": {cid: f"models/clients/{cid}" for cid in CLIENT_IDS},
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--report", type=Path, default=ROOT / "data/reports/three_dataset_federated_results.json")
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 41])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=3)
    args = parser.parse_args()
    report = run(args.data_dir, args.models_dir, args.report, args.seeds,
                 args.rounds, args.local_epochs)
    print(json.dumps({"report": str(args.report), "global_checkpoint": report["global_checkpoint"],
                      "active_clients": report["training"]["client_ids"],
                      "per_client_per_target": report["per_client_per_target_test_mean_sd_across_seeds"]}, indent=2))


if __name__ == "__main__":
    main()
