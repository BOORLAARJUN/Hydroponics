"""Service bridging FastAPI/PostgreSQL with the ML & Federated Learning modules."""

import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from sqlalchemy.orm import Session

from backend.app.config import settings
from backend.app.database import SessionLocal
from backend.app.models.db_models import (
    DatasetRecord,
    ForecastRecord,
    CropCycle,
    HydroponicClient,
    ModelVersion,
    NutrientRecommendation,
    SystemSettings,
    TrainingRound,
    TrainingRun,
)
from ml.datasets.downloader import download_all_datasets
from ml.datasets.preprocessor import prepare_client_partitions
from ml.datasets.schema import CANONICAL_FEATURES, DATASET_REGISTRY, FEATURE_TO_MASK, TARGET_FEATURES
from ml.federated.client import personalize_local_model
from ml.federated.server import run_federated_training
from ml.models.gru_model import load_model_bundle
from ml.optimization.optimizer import CROP_TARGET_DEFAULTS, CropTargetRanges, NutrientOptimizer

logger = logging.getLogger(__name__)


def sync_datasets_and_clients_to_db(db: Session, client_summary: Optional[Dict[str, Any]] = None) -> None:
    """Persist dataset provenance and simulated client metadata to PostgreSQL."""
    for key, prov in DATASET_REGISTRY.items():
        rec = db.query(DatasetRecord).filter(DatasetRecord.key == key).first()
        raw_exists = (settings.DATA_DIR / "raw" / prov.local_filename).exists()
        status = "downloaded" if raw_exists else "pending"
        if rec is None:
            rec = DatasetRecord(
                key=key,
                name=prov.name,
                doi=prov.doi,
                url=prov.url,
                license_name=prov.license_name,
                status=status,
                available_features_json=prov.available_features,
                sampling_notes=prov.sampling_notes,
                limitations=prov.limitations,
            )
            db.add(rec)
        else:
            rec.status = status
            rec.available_features_json = prov.available_features

    # Load client metadata from data/clients/*/metadata.json if summary not passed
    clients_dir = settings.DATA_DIR / "clients"
    if client_summary is None and clients_dir.exists():
        client_summary = {}
        for meta_file in sorted(clients_dir.glob("*/metadata.json")):
            m = json.loads(meta_file.read_text(encoding="utf-8"))
            if m.get("federated_active", True):
                client_summary[m["client_id"]] = m

    if client_summary:
        for cid, meta in client_summary.items():
            c_rec = db.query(HydroponicClient).filter(HydroponicClient.client_id == cid).first()
            if c_rec is None:
                c_rec = HydroponicClient(
                    client_id=cid,
                    display_name=meta["display_name"],
                    is_simulated=True,
                    dataset_key=meta["dataset_key"],
                    crop_type=meta["crop_type"],
                    observed_features_json=meta["observed_features"],
                    total_rows=meta["total_rows"],
                    train_rows=meta["train_rows"],
                    val_rows=meta["val_rows"],
                    test_rows=meta["test_rows"],
                    status="ready",
                )
                db.add(c_rec)
            else:
                c_rec.observed_features_json = meta["observed_features"]
                c_rec.total_rows = meta["total_rows"]
                c_rec.train_rows = meta["train_rows"]
                c_rec.val_rows = meta["val_rows"]
                c_rec.test_rows = meta["test_rows"]
                c_rec.display_name = meta["display_name"]
                c_rec.dataset_key = meta["dataset_key"]
                c_rec.crop_type = meta["crop_type"]
                c_rec.status = "ready"

        active_ids = set(client_summary)
        for c_rec in db.query(HydroponicClient).all():
            if c_rec.client_id not in active_ids:
                c_rec.status = "inactive"

    # Ensure SystemSettings row exists
    sys_cfg = db.query(SystemSettings).first()
    if sys_cfg is None:
        db.add(
            SystemSettings(
                crop_targets_json={k: asdict(v) for k, v in CROP_TARGET_DEFAULTS.items()},
                forecast_window_size=settings.WINDOW_SIZE,
                forecast_horizon=settings.FORECAST_HORIZON,
                resample_freq=settings.RESAMPLE_FREQ,
                fl_config_json={
                    "num_rounds": settings.FL_NUM_ROUNDS,
                    "local_epochs": settings.FL_LOCAL_EPOCHS,
                    "batch_size": settings.FL_BATCH_SIZE,
                    "learning_rate": settings.FL_LEARNING_RATE,
                    "proximal_mu": settings.FEDPROX_MU,
                },
            )
        )
    db.commit()


def execute_dataset_pipeline(db: Session, force_download: bool = False) -> Dict[str, Any]:
    """Download public datasets, preprocess, partition into isolated clients, and sync DB."""
    raw_dir = settings.DATA_DIR / "raw"
    clients_dir = settings.DATA_DIR / "clients"
    download_all_datasets(raw_dir, force=force_download)
    summary = prepare_client_partitions(
        raw_dir=raw_dir,
        clients_dir=clients_dir,
        freq=settings.RESAMPLE_FREQ,
        window_size=settings.WINDOW_SIZE,
        forecast_horizon=settings.FORECAST_HORIZON,
    )
    sync_datasets_and_clients_to_db(db, summary)
    return summary


def run_federated_job_sync(
    run_id: str,
    num_rounds: int,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    proximal_mu: float,
    fraction_fit: float,
    client_ids: Optional[List[str]] = None,
) -> None:
    """Execute Flower FedProx training and persist rounds + model versions to PostgreSQL."""
    db = SessionLocal()
    try:
        def on_round(round_summary: Dict[str, Any]) -> None:
            run_row = db.query(TrainingRun).filter(TrainingRun.run_id == run_id).first()
            if run_row:
                run_row.current_round = round_summary["round"]

            db.add(
                TrainingRound(
                    run_id=run_id,
                    round_number=round_summary["round"],
                    version_tag=round_summary["version"],
                    participating_clients_json=round_summary["participating_clients"],
                    global_test_loss=round_summary["global_test_loss"],
                    global_mae=round_summary["global_mae"],
                    global_rmse=round_summary["global_rmse"],
                    global_r2=round_summary["global_r2"],
                    client_metrics_json=round_summary["client_eval_metrics"],
                )
            )
            # Deactivate previous global active flags and register new version
            db.query(ModelVersion).filter(ModelVersion.model_type == "global").update({"is_active": False})
            db.add(
                ModelVersion(
                    version_tag=round_summary["version"],
                    model_type="global",
                    client_id=None,
                    round_number=round_summary["round"],
                    bundle_path=str(settings.MODELS_DIR / "global" / round_summary["version"]),
                    metrics_json={
                        "mae": round_summary["global_mae"],
                        "rmse": round_summary["global_rmse"],
                        "r2": round_summary["global_r2"],
                        "test_loss": round_summary["global_test_loss"],
                    },
                    is_active=True,
                )
            )
            # Update per-client latest metrics
            for cid, c_eval in round_summary["client_eval_metrics"].items():
                c_row = db.query(HydroponicClient).filter(HydroponicClient.client_id == cid).first()
                if c_row:
                    c_row.last_mae = c_eval.get("overall_mae")
                    c_row.last_rmse = c_eval.get("overall_rmse")
                    c_row.last_r2 = c_eval.get("overall_r2")
            db.commit()

        run_federated_training(
            clients_data_dir=settings.DATA_DIR / "clients",
            models_dir=settings.MODELS_DIR,
            client_ids=client_ids,
            num_rounds=num_rounds,
            local_epochs=local_epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            proximal_mu=proximal_mu,
            fraction_fit=fraction_fit,
            window_size=settings.WINDOW_SIZE,
            forecast_horizon=settings.FORECAST_HORIZON,
            on_round_complete=on_round,
        )

        run_row = db.query(TrainingRun).filter(TrainingRun.run_id == run_id).first()
        if run_row:
            run_row.status = "completed"
            run_row.completed_at = datetime.now(timezone.utc)
            db.commit()
    except Exception as exc:
        logger.exception("Federated training run %s failed: %s", run_id, exc)
        run_row = db.query(TrainingRun).filter(TrainingRun.run_id == run_id).first()
        if run_row:
            run_row.status = "failed"
            run_row.error_message = str(exc)
            run_row.completed_at = datetime.now(timezone.utc)
            db.commit()
    finally:
        db.close()


def _resolve_model_bundle(client_id: str, prefer_personalized: bool = True) -> Optional[Path]:
    if prefer_personalized:
        local_dir = settings.MODELS_DIR / "clients" / client_id
        if (local_dir / "weights.pt").exists():
            return local_dir
    global_latest = settings.MODELS_DIR / "global" / "latest"
    if (global_latest / "weights.pt").exists():
        return global_latest
    return None


def _get_client_recent_df(client_id: str, limit: int = 96) -> pd.DataFrame:
    test_path = settings.DATA_DIR / "clients" / client_id / "test.csv"
    if not test_path.exists():
        raise FileNotFoundError(f"Client partition not found for '{client_id}'")
    df = pd.read_csv(test_path)
    return df.tail(limit).reset_index(drop=True)


def generate_client_forecast(
    db: Session,
    client_id: str,
    prefer_personalized: bool = True,
) -> Dict[str, Any]:
    """Generate multi-horizon forecast for a client, or return honest not-trained state."""
    client_row = db.query(HydroponicClient).filter(HydroponicClient.client_id == client_id).first()
    if client_row is None:
        raise ValueError(f"Unknown client_id: {client_id}")

    bundle_dir = _resolve_model_bundle(client_id, prefer_personalized=prefer_personalized)
    if bundle_dir is None:
        return {
            "client_id": client_id,
            "model_trained": False,
            "status": "model_not_trained",
            "message": "Global federated model has not been trained yet. Run federated training first.",
            "predictions": [],
        }

    model, preprocessor, meta = load_model_bundle(bundle_dir)
    recent_df = _get_client_recent_df(client_id, limit=max(preprocessor.window_size, 48))
    if len(recent_df) < preprocessor.window_size:
        return {
            "client_id": client_id,
            "model_trained": True,
            "status": "insufficient_history",
            "message": f"Need at least {preprocessor.window_size} observations for inference.",
            "predictions": [],
        }

    window_df = recent_df.tail(preprocessor.window_size).reset_index(drop=True)
    x_arr = preprocessor.transform_inputs(window_df)
    x_tensor = torch.from_numpy(x_arr).unsqueeze(0)
    with torch.no_grad():
        pred_norm = model(x_tensor).numpy()
    pred_phys = preprocessor.inverse_transform_targets(pred_norm)[0]  # (horizon, 3)

    observed_set = set(client_row.observed_features_json or [])
    last_ts = pd.to_datetime(window_df["timestamp"].iloc[-1])
    step_delta = pd.Timedelta(settings.RESAMPLE_FREQ)
    step_minutes = int(step_delta.total_seconds() // 60)

    predictions: List[Dict[str, Any]] = []
    for h_idx in range(pred_phys.shape[0]):
        fut_ts = last_ts + step_delta * (h_idx + 1)
        row_pred: Dict[str, Any] = {
            "step": h_idx + 1,
            "horizon_minutes": (h_idx + 1) * step_minutes,
            "timestamp": fut_ts.isoformat(),
        }
        for t_idx, t_name in enumerate(TARGET_FEATURES):
            # Only expose predictions for targets genuinely observed in this client's dataset
            row_pred[t_name] = round(float(pred_phys[h_idx, t_idx]), 3) if t_name in observed_set else None
        predictions.append(row_pred)

    version_tag = str(meta.get("version") or meta.get("base_global_version") or "local")
    db.add(
        ForecastRecord(
            client_id=client_id,
            model_version=version_tag,
            horizon_steps=len(predictions),
            step_minutes=step_minutes,
            forecast_json=predictions,
        )
    )
    db.commit()

    # Latest observed values for comparison
    latest_row = window_df.iloc[-1]
    current_obs: Dict[str, Optional[float]] = {}
    for col in CANONICAL_FEATURES:
        m_col = FEATURE_TO_MASK[col]
        if col in observed_set and float(latest_row.get(m_col, 0.0)) > 0.5:
            current_obs[col] = round(float(latest_row[col]), 3)
        else:
            current_obs[col] = None

    return {
        "client_id": client_id,
        "model_trained": True,
        "status": "ready",
        "model_version": version_tag,
        "model_type": meta.get("model_type", "global"),
        "observed_features": sorted(observed_set),
        "current_observation": current_obs,
        "last_timestamp": str(last_ts),
        "step_minutes": step_minutes,
        "predictions": predictions,
    }


def _cycle_stage_targets(cycle: CropCycle, base: CropTargetRanges) -> CropTargetRanges:
    profile = (cycle.stage_targets_json or {}).get(cycle.current_stage) or {}
    return CropTargetRanges(
        crop_type=cycle.crop_type,
        tds_min=float(profile.get("tds_min", base.tds_min)),
        tds_max=float(profile.get("tds_max", base.tds_max)),
        ph_min=float(profile.get("ph_min", base.ph_min)),
        ph_max=float(profile.get("ph_max", base.ph_max)),
        ec_min=float(profile.get("ec_min", base.ec_min)),
        ec_max=float(profile.get("ec_max", base.ec_max)),
        max_tds_step_ppm=base.max_tds_step_ppm,
        max_ph_step=base.max_ph_step,
        max_ec_step=base.max_ec_step,
    )


def _outcome_calibrate_targets(db: Session, client_id: str, cycle: CropCycle, stage_targets: CropTargetRanges,
                               base: CropTargetRanges) -> tuple[CropTargetRanges, int]:
    """Blend successful same-crop/stage user profiles after three outcomes, with tight prior bounds."""
    rows = db.query(CropCycle).filter(
        CropCycle.client_id == client_id, CropCycle.crop_type == cycle.crop_type,
        CropCycle.status == "harvested",
    ).all()
    samples = []
    for row in rows:
        harvest = row.harvest_json or {}
        profile = (harvest.get("stage_targets_used") or {}).get(cycle.current_stage)
        score = harvest.get("outcome_score")
        if profile and score is not None:
            samples.append((profile, max(0.05, float(score))))
    if len(samples) < 3:
        return stage_targets, len(samples)

    def blend(key: str, baseline: float, configured: float) -> float:
        weighted = sum(float(profile[key]) * weight for profile, weight in samples) / sum(w for _, w in samples)
        candidate = 0.5 * configured + 0.5 * weighted
        return min(baseline * 1.10, max(baseline * 0.90, candidate))

    tds_mid = blend("tds_mid", (base.tds_min + base.tds_max) / 2, (stage_targets.tds_min + stage_targets.tds_max) / 2)
    ec_mid = blend("ec_mid", (base.ec_min + base.ec_max) / 2, (stage_targets.ec_min + stage_targets.ec_max) / 2)
    ph_mid = blend("ph_mid", (base.ph_min + base.ph_max) / 2, (stage_targets.ph_min + stage_targets.ph_max) / 2)
    tds_width = stage_targets.tds_max - stage_targets.tds_min
    ec_width = stage_targets.ec_max - stage_targets.ec_min
    ph_width = stage_targets.ph_max - stage_targets.ph_min
    ph_mid = min((base.ph_min + base.ph_max) / 2 + 0.2, max((base.ph_min + base.ph_max) / 2 - 0.2, ph_mid))
    tds_min = max(base.tds_min * 0.90, tds_mid - tds_width / 2)
    tds_max = min(base.tds_max * 1.10, tds_mid + tds_width / 2)
    ec_min = max(base.ec_min * 0.90, ec_mid - ec_width / 2)
    ec_max = min(base.ec_max * 1.10, ec_mid + ec_width / 2)
    ph_min = max(base.ph_min - 0.2, ph_mid - ph_width / 2)
    ph_max = min(base.ph_max + 0.2, ph_mid + ph_width / 2)
    return CropTargetRanges(
        crop_type=cycle.crop_type,
        tds_min=tds_min, tds_max=max(tds_min, tds_max),
        ph_min=ph_min, ph_max=max(ph_min, ph_max),
        ec_min=ec_min, ec_max=max(ec_min, ec_max),
        max_tds_step_ppm=base.max_tds_step_ppm, max_ph_step=base.max_ph_step, max_ec_step=base.max_ec_step,
    ), len(samples)


def generate_client_optimization(db: Session, client_id: str, cycle_id: Optional[int] = None) -> Dict[str, Any]:
    """Run reactive + proactive nutrient optimization for a client."""
    client_row = db.query(HydroponicClient).filter(HydroponicClient.client_id == client_id).first()
    if client_row is None:
        raise ValueError(f"Unknown client_id: {client_id}")

    forecast_res = generate_client_forecast(db, client_id)
    recent_df = _get_client_recent_df(client_id, limit=12)
    observed_set = set(client_row.observed_features_json or [])
    latest_row = recent_df.iloc[-1]

    current: Dict[str, Optional[float]] = {}
    for col in ("tds_ppm", "ph", "ec_ms_cm"):
        m_col = FEATURE_TO_MASK[col]
        if col in observed_set and float(latest_row.get(m_col, 0.0)) > 0.5:
            current[col] = float(latest_row[col])
        else:
            current[col] = None

    # Use final horizon step (e.g. +1 hour) for proactive check if model is trained
    predicted: Dict[str, Optional[float]] = {"tds_ppm": None, "ph": None, "ec_ms_cm": None}
    if forecast_res.get("model_trained") and forecast_res.get("predictions"):
        last_pred = forecast_res["predictions"][-1]
        for col in ("tds_ppm", "ph", "ec_ms_cm"):
            predicted[col] = last_pred.get(col)

    sys_cfg = db.query(SystemSettings).first()
    crop_targets = CROP_TARGET_DEFAULTS.get(client_row.crop_type, CROP_TARGET_DEFAULTS["Lettuce (Hydroponic)"])
    if sys_cfg and client_row.crop_type in (sys_cfg.crop_targets_json or {}):
        raw_t = sys_cfg.crop_targets_json[client_row.crop_type]
        crop_targets = CropTargetRanges(**raw_t)

    cycle = None
    outcome_count = 0
    if cycle_id is not None:
        cycle = db.query(CropCycle).filter(CropCycle.id == cycle_id, CropCycle.client_id == client_id).first()
        if cycle is None:
            raise ValueError(f"Unknown crop cycle '{cycle_id}' for client '{client_id}'")
        base_targets = crop_targets
        crop_targets = _cycle_stage_targets(cycle, crop_targets)
        crop_targets, outcome_count = _outcome_calibrate_targets(
            db, client_id, cycle, crop_targets, base_targets
        )

    optimizer = NutrientOptimizer(targets=crop_targets)
    result = optimizer.evaluate(current=current, predicted=predicted).to_dict()
    result["client_id"] = client_id
    result["model_trained"] = forecast_res.get("model_trained", False)
    result["cycle_id"] = cycle.id if cycle else None
    result["growth_stage"] = cycle.current_stage if cycle else None
    result["target_basis"] = (
        "outcome_calibrated_stage_profile" if cycle and outcome_count >= 3
        else "configured_cycle_stage_profile" if cycle
        else "configured_crop_profile"
    )
    result["outcome_cycles_available"] = outcome_count
    result["outcome_adaptation"] = (
        "Bounded exploratory calibration from same-crop harvest outcomes (minimum three records)."
        if outcome_count >= 3 else "Using configured crop/stage profile; three same-crop harvest outcomes are required before bounded calibration."
    )

    db.add(
        NutrientRecommendation(
            client_id=client_id,
            crop_type=result["crop_type"],
            overall_status=result["overall_status"],
            recommendations_json=result["recommendations"],
        )
    )
    db.commit()
    return result


def personalize_client(db: Session, client_id: str, epochs: int = 3, learning_rate: float = 5e-4) -> Dict[str, Any]:
    global_latest = settings.MODELS_DIR / "global" / "latest"
    if not (global_latest / "weights.pt").exists():
        raise RuntimeError("Global model has not been trained yet.")
    res = personalize_local_model(
        client_id=client_id,
        clients_data_dir=settings.DATA_DIR / "clients",
        global_bundle_dir=global_latest,
        clients_model_dir=settings.MODELS_DIR / "clients",
        epochs=epochs,
        learning_rate=learning_rate,
    )
    test_m = res.get("test_metrics", {})
    c_row = db.query(HydroponicClient).filter(HydroponicClient.client_id == client_id).first()
    if c_row:
        c_row.last_mae = test_m.get("overall_mae")
        c_row.last_rmse = test_m.get("overall_rmse")
        c_row.last_r2 = test_m.get("overall_r2")
    db.add(
        ModelVersion(
            version_tag=f"local_{client_id}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}",
            model_type="local_personalized",
            client_id=client_id,
            round_number=0,
            bundle_path=str(settings.MODELS_DIR / "clients" / client_id),
            metrics_json=test_m,
            is_active=True,
        )
    )
    db.commit()
    return res
