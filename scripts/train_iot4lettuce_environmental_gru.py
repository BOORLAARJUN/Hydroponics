"""Train and evaluate a FedProx GRU on verified IoT4Lettuce climate streams.

Only documented climate CSVs are read. Each source/station is an isolated
simulated client, and each client is split chronologically before sequences are
built. Raw source files are never modified.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from ml.models.environmental_gru import (
    ENV_MASKS, ENV_TARGETS, ENV_MEANS_DEFAULT, ENV_STDS_DEFAULT,
    EnvironmentalGRU, masked_mse, normalize_values, save_environment_bundle,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/raw/IoT4Lettuce/IoT4Lettuce"
DEFAULT_MODEL = ROOT / "models/environmental/iot4lettuce_gru"
DEFAULT_REPORT = ROOT / "data/reports/iot4lettuce_environmental_results.json"
WINDOW, HORIZON, GAP = 12, 4, 16


def read_stream(path: Path, station: str | None, name: str) -> tuple[pd.DataFrame, dict[str, int]]:
    raw = pd.read_csv(path, encoding="cp1252")
    date_col = next(c for c in raw.columns if c.casefold() == "date")
    time_col = next(c for c in raw.columns if c.casefold() == "timestamp")
    raw["datetime"] = pd.to_datetime(
        raw[date_col].astype("string").str.strip() + " " + raw[time_col].astype("string").str.strip(),
        format="%d/%m/%Y %H:%M:%S", errors="coerce", dayfirst=True,
    )
    if station is not None:
        station_col = next(c for c in raw.columns if c.casefold() == "station")
        raw = raw[raw[station_col].astype("string").str.strip() == station]
    out = pd.DataFrame({"timestamp": raw["datetime"]})
    out[ENV_TARGETS[0]] = next((pd.to_numeric(raw[c], errors="coerce") for c in raw.columns
                                if "temperature" in c.casefold()), np.nan)
    out[ENV_TARGETS[1]] = next((pd.to_numeric(raw[c], errors="coerce") for c in raw.columns
                                if "humidity" in c.casefold()), np.nan)
    out[ENV_TARGETS[2]] = next((pd.to_numeric(raw[c], errors="coerce") for c in raw.columns
                                if c.casefold().startswith("par (")), np.nan)
    out = out.dropna(subset=["timestamp"]).sort_values("timestamp")
    invalid = {
        ENV_TARGETS[0]: int(((out[ENV_TARGETS[0]] < -10) | (out[ENV_TARGETS[0]] > 60)).sum()),
        ENV_TARGETS[1]: int(((out[ENV_TARGETS[1]] < 0) | (out[ENV_TARGETS[1]] > 100)).sum()),
        ENV_TARGETS[2]: int(((out[ENV_TARGETS[2]] < 0) | (out[ENV_TARGETS[2]] > 3000)).sum()),
    }
    out.loc[~out[ENV_TARGETS[0]].between(-10, 60), ENV_TARGETS[0]] = np.nan
    out.loc[~out[ENV_TARGETS[1]].between(0, 100), ENV_TARGETS[1]] = np.nan
    out.loc[~out[ENV_TARGETS[2]].between(0, 3000), ENV_TARGETS[2]] = np.nan
    hourly = out.set_index("timestamp")[ENV_TARGETS].resample("1h").mean()
    hourly.index.name = "timestamp"
    hourly.attrs["source_rows"] = int(len(out))
    hourly.attrs["invalid_values"] = invalid
    hourly.attrs["client_id"] = name
    return hourly, invalid


def load_streams(data_root: Path) -> dict[str, pd.DataFrame]:
    inside_path = data_root / "03_Climate/inside.csv"
    inside_raw = pd.read_csv(inside_path, encoding="cp1252")
    station_col = next(c for c in inside_raw.columns if c.casefold() == "station")
    stations = sorted(inside_raw[station_col].dropna().astype(str).str.strip().unique())
    streams: dict[str, pd.DataFrame] = {}
    for station in stations:
        streams[f"inside_station_{station}"] = read_stream(inside_path, station, f"inside_station_{station}")[0]
    streams["outside"] = read_stream(data_root / "03_Climate/outside.csv", None, "outside")[0]
    streams["par"] = read_stream(data_root / "03_Climate/PAR.csv", None, "par")[0]
    return streams


def split_streams(streams: dict[str, pd.DataFrame]) -> tuple[dict[str, dict[str, pd.DataFrame]], dict[str, Any]]:
    result: dict[str, dict[str, pd.DataFrame]] = {}
    summary: dict[str, Any] = {}
    for cid, frame in streams.items():
        n = len(frame)
        train_end = int(n * 0.70)
        val_start = min(train_end + GAP, n)
        val_end = int(n * 0.85)
        test_start = min(val_end + GAP, n)
        result[cid] = {
            "train": frame.iloc[:train_end].copy(),
            "val": frame.iloc[val_start:val_end].copy(),
            "test": frame.iloc[test_start:].copy(),
        }
        summary[cid] = {
            "hourly_rows": n, "train_rows": train_end,
            "val_rows": max(0, val_end - val_start),
            "test_rows": max(0, n - test_start),
            "start": str(frame.index.min()), "end": str(frame.index.max()),
            "observed_targets": [c for c in ENV_TARGETS if frame[c].notna().any()],
            "source_rows": frame.attrs.get("source_rows"),
            "out_of_range_values_masked": frame.attrs.get("invalid_values", {}),
        }
    return result, summary


def scaler_from_train(parts: dict[str, dict[str, pd.DataFrame]]) -> tuple[np.ndarray, np.ndarray]:
    means, stds = [], []
    for col, default_mean, default_std in zip(ENV_TARGETS, ENV_MEANS_DEFAULT, ENV_STDS_DEFAULT):
        values = np.concatenate([
            p["train"][col].dropna().to_numpy(dtype=np.float64)
            for p in parts.values() if p["train"][col].notna().any()
        ])
        means.append(float(values.mean()) if len(values) else default_mean)
        std = float(values.std()) if len(values) else default_std
        stds.append(max(std, 1e-4))
    return np.asarray(means, dtype=np.float32), np.asarray(stds, dtype=np.float32)


def make_sequences(frame: pd.DataFrame, means: np.ndarray, stds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = frame[ENV_TARGETS].to_numpy(dtype=np.float32)
    mask = np.isfinite(values).astype(np.float32)
    normalized = np.where(mask > 0, normalize_values(np.nan_to_num(values), means, stds), 0.0)
    x_all = np.concatenate([normalized, mask], axis=1).astype(np.float32)
    y_all = normalized
    xs, ys, ms = [], [], []
    for i in range(len(frame) - WINDOW - HORIZON + 1):
        x = x_all[i:i + WINDOW]
        ymask = mask[i + WINDOW:i + WINDOW + HORIZON]
        if x[:, 3:].sum() == 0 or ymask.sum() == 0:
            continue
        xs.append(x)
        ys.append(y_all[i + WINDOW:i + WINDOW + HORIZON])
        ms.append(ymask)
    if not xs:
        return (np.empty((0, WINDOW, 6), np.float32), np.empty((0, HORIZON, 3), np.float32),
                np.empty((0, HORIZON, 3), np.float32))
    return np.stack(xs), np.stack(ys), np.stack(ms)


def get_parameters(model: EnvironmentalGRU) -> list[np.ndarray]:
    return [v.detach().cpu().numpy().copy() for v in model.state_dict().values()]


def set_parameters(model: EnvironmentalGRU, params: list[np.ndarray]) -> None:
    model.load_state_dict({k: torch.tensor(v) for k, v in zip(model.state_dict().keys(), params)}, strict=True)


def evaluate(model: EnvironmentalGRU, arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
             means: np.ndarray, stds: np.ndarray) -> tuple[float, dict[str, Any], dict[str, Any]]:
    x, y, mask = arrays
    if not len(x):
        empty = {k: {"mae": None, "rmse": None, "r2": None, "count": 0} for k in ENV_TARGETS}
        return float("nan"), empty, empty
    model.eval()
    with torch.no_grad():
        pred_norm = model(torch.from_numpy(x)).numpy()
        loss = float(masked_mse(torch.from_numpy(pred_norm), torch.from_numpy(y), torch.from_numpy(mask)))
    truth = y * stds + means
    pred = pred_norm * stds + means
    model_metrics, baseline_metrics = {}, {}
    # Persistence repeats the latest observed value in the input window for each variable.
    input_mask = x[:, :, 3:] > 0.5
    input_values = x[:, :, :3]
    time_idx = np.broadcast_to(np.arange(WINDOW), input_mask.shape[:2])
    last_idx = np.where(input_mask, time_idx[:, :, None], -1).max(axis=1)
    baseline = np.zeros((len(x), HORIZON, 3), dtype=np.float32)
    has_baseline = last_idx >= 0
    for idx in range(3):
        safe_idx = np.maximum(last_idx[:, idx], 0)
        latest = input_values[np.arange(len(x)), safe_idx, idx] * stds[idx] + means[idx]
        baseline[:, :, idx] = latest[:, None]
    for idx, name in enumerate(ENV_TARGETS):
        m = mask[:, :, idx] > 0.5
        model_metrics[name] = _metric(truth[:, :, idx][m], pred[:, :, idx][m])
        bm = m & np.repeat(has_baseline[:, idx, None], HORIZON, axis=1)
        baseline_metrics[name] = _metric(truth[:, :, idx][bm], baseline[:, :, idx][bm])
    return loss, model_metrics, baseline_metrics


def _metric(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    if not len(y):
        return {"mae": None, "rmse": None, "r2": None, "count": 0}
    err = p - y
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((err ** 2).sum()) / ss_tot if ss_tot > 1e-12 else None
    return {"mae": round(float(np.abs(err).mean()), 5),
            "rmse": round(float(np.sqrt((err ** 2).mean())), 5),
            "r2": round(r2, 5) if r2 is not None else None, "count": int(len(y))}


def _mean_std(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    valid_rows = [row for row in rows if any(row.get(metric) is not None for metric in ("mae", "rmse", "r2"))]
    for metric in ("mae", "rmse", "r2"):
        values = [row[metric] for row in rows if row.get(metric) is not None]
        out[metric] = round(float(np.mean(values)), 5) if values else None
        out[f"{metric}_sd"] = round(float(np.std(values, ddof=1)), 5) if len(values) > 1 else 0.0 if values else None
    out["n_seeds"] = len(valid_rows)
    return out


def train_local(initial: list[np.ndarray], arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
                cfg: dict[str, Any]) -> tuple[list[np.ndarray], int, float]:
    x, y, mask = arrays
    model = EnvironmentalGRU()
    set_parameters(model, initial)
    if not len(x):
        return get_parameters(model), 0, 0.0
    anchor = [p.detach().clone() for p in model.parameters()]
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(mask)),
                        batch_size=min(cfg["batch_size"], len(x)), shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    losses = []
    model.train()
    for _ in range(cfg["local_epochs"]):
        for xb, yb, mb in loader:
            opt.zero_grad()
            loss = masked_mse(model(xb), yb, mb)
            prox = sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), anchor)) * 0.5
            (loss + cfg["proximal_mu"] * prox).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach()))
    return get_parameters(model), len(x), float(np.mean(losses))


def run_experiment(data_root: Path, model_dir: Path, report_path: Path,
                   seeds: list[int], rounds: int, local_epochs: int) -> dict[str, Any]:
    streams = load_streams(data_root)
    parts, client_summary = split_streams(streams)
    means, stds = scaler_from_train(parts)
    arrays = {cid: {split: make_sequences(frame, means, stds) for split, frame in split_map.items()}
              for cid, split_map in parts.items()}
    cfg = {"rounds": rounds, "local_epochs": local_epochs, "batch_size": 32,
           "learning_rate": 0.001, "proximal_mu": 0.01, "fraction_fit": 1.0}
    seed_results = []
    checkpoint_model: EnvironmentalGRU | None = None
    checkpoint_round = 0
    for seed in seeds:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        model = EnvironmentalGRU()
        global_params = get_parameters(model)
        best_loss, best_params, best_round = float("inf"), global_params, 0
        round_rows = []
        for rnd in range(1, rounds + 1):
            updates = [train_local(global_params, arrays[cid]["train"], cfg) for cid in sorted(arrays)]
            total = sum(n for _, n, _ in updates)
            global_params = [sum(params[j] * n for params, n, _ in updates) / max(total, 1)
                             for j in range(len(global_params))]
            set_parameters(model, global_params)
            val_numer = val_denom = 0.0
            for cid in arrays:
                loss, _, _ = evaluate(model, arrays[cid]["val"], means, stds)
                n = len(arrays[cid]["val"][0])
                if n and np.isfinite(loss):
                    val_numer += loss * n; val_denom += n
            val_loss = val_numer / val_denom if val_denom else float("inf")
            round_rows.append({"round": rnd, "val_masked_mse": val_loss,
                               "client_train_loss": {cid: round(item[2], 6) for cid, item in zip(sorted(arrays), updates)}})
            if val_loss < best_loss:
                best_loss, best_params, best_round = val_loss, [p.copy() for p in global_params], rnd
        set_parameters(model, best_params)
        client_metrics = {}
        for cid in arrays:
            test_loss, test_metric, baseline_metric = evaluate(model, arrays[cid]["test"], means, stds)
            val_loss, val_metric, _ = evaluate(model, arrays[cid]["val"], means, stds)
            client_metrics[cid] = {"validation_masked_mse": val_loss, "validation": val_metric,
                                   "test_masked_mse": test_loss, "test": test_metric,
                                   "persistence_baseline": baseline_metric,
                                   "sequence_counts": {s: len(arrays[cid][s][0]) for s in ("train", "val", "test")}}
        seed_results.append({"seed": seed, "selected_round": best_round, "best_validation_masked_mse": best_loss,
                             "rounds": round_rows, "clients": client_metrics})
        if seed == seeds[0]:
            checkpoint_model = model
            checkpoint_round = best_round

    # Report macro-client results separately; do not combine incompatible units into one score.
    macro_client = {}
    per_client_summary = {}
    for target in ENV_TARGETS:
        vals = [r["clients"][cid]["test"][target] for r in seed_results for cid in sorted(arrays)]
        seed_model_rows = []
        seed_baseline_rows = []
        for r in seed_results:
            for metric_source, rows_out in (("test", seed_model_rows), ("persistence_baseline", seed_baseline_rows)):
                client_rows = [r["clients"][cid][metric_source][target] for cid in sorted(arrays)]
                rows_out.append({metric: float(np.mean([row[metric] for row in client_rows if row[metric] is not None]))
                                 if any(row[metric] is not None for row in client_rows) else None
                                 for metric in ("mae", "rmse", "r2")})
        macro_client[target] = _mean_std(seed_model_rows)
        macro_client[target]["forecast_value_count_per_seed"] = int(sum(
            r["clients"][cid]["test"][target]["count"] for cid in arrays for r in seed_results
        ) // max(len(seed_results), 1))
        macro_client[target]["persistence_baseline"] = _mean_std(seed_baseline_rows)
        macro_client[target]["persistence_baseline"]["forecast_value_count_per_seed"] = int(sum(
            r["clients"][cid]["persistence_baseline"][target]["count"]
            for cid in arrays for r in seed_results
        ) // max(len(seed_results), 1))
    for cid in sorted(arrays):
        per_client_summary[cid] = {}
        for target in ENV_TARGETS:
            model_rows = [r["clients"][cid]["test"][target] for r in seed_results]
            baseline_rows = [r["clients"][cid]["persistence_baseline"][target] for r in seed_results]
            per_client_summary[cid][target] = {
                "gru": _mean_std(model_rows),
                "persistence_baseline": _mean_std(baseline_rows),
            }
    report = {"task": "IoT4Lettuce environmental four-step hourly GRU forecast",
              "data_root": "data/raw/IoT4Lettuce/IoT4Lettuce", "window_hours": WINDOW, "horizon_hours": HORIZON,
              "gap_hours": GAP, "client_partitions": client_summary, "client_sequences": {
                  cid: {s: len(arrays[cid][s][0]) for s in ("train", "val", "test")} for cid in arrays},
              "training": {**cfg, "seeds": seeds, "model": "2-layer GRU hidden=64 dropout=0.15",
                           "scaler_means": means.tolist(), "scaler_stds": stds.tolist(),
                           "outlier_policy": "temperature [-10,60] C; humidity [0,100]%; PAR [0,3000] umol m-2 s-1; no imputation"},
              "macro_client_test_metrics_across_seeds": macro_client,
              "per_client_test_metrics_across_seeds": per_client_summary,
              "seed_results": seed_results,
              "checkpoint_seed": seeds[0], "checkpoint_selected_round": checkpoint_round}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if checkpoint_model is not None:
        save_environment_bundle(model_dir, checkpoint_model, means, stds, {
            "task": report["task"], "seed": seeds[0], "selected_round": checkpoint_round,
            "training_config": cfg, "evaluation_report": "data/reports/iot4lettuce_environmental_results.json",
            "clients": list(arrays), "test_metrics": seed_results[0]["clients"],
        })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 29, 41])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--local-epochs", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = run_experiment(args.data_root, args.model_dir, args.report, args.seeds,
                            args.rounds, args.local_epochs)
    print(json.dumps({"report": str(args.report), "model": str(args.model_dir),
                      "metrics": result["macro_client_test_metrics_across_seeds"]}, indent=2))


if __name__ == "__main__":
    main()
