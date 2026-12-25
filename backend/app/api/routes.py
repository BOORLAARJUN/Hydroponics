"""Complete REST API endpoints for the Federated Hydroponic Optimization System."""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import text
from sqlalchemy.orm import Session

from backend.app.auth import (
    create_access_token,
    get_current_user,
    require_roles,
    verify_password,
)
from backend.app.config import settings
from backend.app.database import get_db
from backend.app.models.db_models import (
    DatasetRecord,
    FeedbackRecord,
    HydroponicClient,
    ModelVersion,
    NutrientRecommendation,
    SensorObservation,
    SystemSettings,
    TrainingRound,
    TrainingRun,
    User,
)
from backend.app.schemas import (
    FederatedTrainRequest,
    FeedbackCreateRequest,
    PersonalizeRequest,
    SensorIngestRequest,
    SettingsUpdateRequest,
    TokenResponse,
    UserOut,
)
from backend.app.services.ml_service import (
    execute_dataset_pipeline,
    generate_client_forecast,
    generate_client_optimization,
    personalize_client,
    run_federated_job_sync,
    sync_datasets_and_clients_to_db,
)
from ml.datasets.downloader import import_manual_dataset
from ml.datasets.schema import CANONICAL_FEATURES, FEATURE_TO_MASK
from ml.optimization.feedback import append_feedback_to_client_buffer, compute_prediction_error

router = APIRouter(prefix="/api")


@router.get("/health")
def health_check(db: Session = Depends(get_db)) -> Dict[str, Any]:
    db_ok = True
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False
    global_trained = (settings.MODELS_DIR / "global" / "latest" / "weights.pt").exists()
    active_run = db.query(TrainingRun).filter(TrainingRun.status == "running").first()
    return {
        "status": "healthy" if db_ok else "degraded",
        "database": "connected" if db_ok else "error",
        "global_model_trained": global_trained,
        "training_in_progress": active_run is not None,
        "active_run_id": active_run.run_id if active_run else None,
    }


@router.post("/auth/login", response_model=TokenResponse)
def login(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
) -> TokenResponse:
    user = db.query(User).filter(User.username == form_data.username, User.is_active.is_(True)).first()
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
        )
    token = create_access_token(subject=user.username, role=user.role)
    return TokenResponse(access_token=token, username=user.username, role=user.role)


@router.get("/auth/me", response_model=UserOut)
def get_me(current_user: User = Depends(get_current_user)) -> UserOut:
    return UserOut(username=current_user.username, role=current_user.role, is_active=current_user.is_active)


# --- Dataset Management ---
@router.get("/datasets")
def list_datasets(
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    rows = db.query(DatasetRecord).order_by(DatasetRecord.id).all()
    return [
        {
            "key": r.key,
            "name": r.name,
            "doi": r.doi,
            "url": r.url,
            "license_name": r.license_name,
            "status": r.status,
            "available_features": r.available_features_json,
            "sampling_notes": r.sampling_notes,
            "limitations": r.limitations,
        }
        for r in rows
    ]


@router.post("/datasets/prepare")
def prepare_datasets(
    force_download: bool = False,
    db: Session = Depends(get_db),
    _: User = Depends(require_roles(["admin"])),
) -> Dict[str, Any]:
    try:
        summary = execute_dataset_pipeline(db, force_download=force_download)
        return {"status": "completed", "clients": summary}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Dataset preparation failed: {exc}") from exc


@router.post("/datasets/import")
def manual_import_dataset(
    file: UploadFile = File(...),
    dataset_name: str = Form(...),
    timestamp_col: str = Form(...),
    column_mapping_json: str = Form(...),
    _: User = Depends(require_roles(["admin", "operator"])),
) -> Dict[str, Any]:
    try:
        mapping = json.loads(column_mapping_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid column_mapping_json") from exc

    manual_dir = settings.DATA_DIR / "raw" / "manual"
    manual_dir.mkdir(parents=True, exist_ok=True)
    raw_dest = manual_dir / (file.filename or "manual_upload.csv")
    with open(raw_dest, "wb") as out:
        shutil.copyfileobj(file.file, out)

    norm_dest = settings.DATA_DIR / "processed" / f"{dataset_name}.csv"
    try:
        out_path = import_manual_dataset(raw_dest, timestamp_col, mapping, norm_dest)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "imported", "normalized_path": str(out_path)}


# --- Client Management & Simulated Live Monitoring ---
@router.get("/clients")
def list_clients(
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    clients = db.query(HydroponicClient).order_by(HydroponicClient.client_id).all()
    results = []
    for c in clients:
        has_local = (settings.MODELS_DIR / "clients" / c.client_id / "weights.pt").exists()
        results.append(
            {
                "client_id": c.client_id,
                "display_name": c.display_name,
                "is_simulated": c.is_simulated,
                "simulation_label": "Simulated Federated Client (Public Dataset Partition)",
                "dataset_key": c.dataset_key,
                "crop_type": c.crop_type,
                "observed_features": c.observed_features_json,
                "total_rows": c.total_rows,
                "train_rows": c.train_rows,
                "val_rows": c.val_rows,
                "test_rows": c.test_rows,
                "status": c.status,
                "has_local_model": has_local,
                "last_mae": c.last_mae,
                "last_rmse": c.last_rmse,
                "last_r2": c.last_r2,
            }
        )
    return results


@router.get("/clients/{client_id}/readings")
def get_client_readings(
    client_id: str,
    limit: int = 96,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> Dict[str, Any]:
    client = db.query(HydroponicClient).filter(HydroponicClient.client_id == client_id).first()
    if not client:
        raise HTTPException(status_code=404, detail=f"Client '{client_id}' not found")

    test_path = settings.DATA_DIR / "clients" / client_id / "test.csv"
    if not test_path.exists():
        return {
            "client_id": client_id,
            "data_source": "historical_simulation",
            "is_live_hardware": False,
            "readings": [],
        }

    df = pd.read_csv(test_path).tail(limit)
    observed = set(client.observed_features_json or [])
    readings = []
    for _, row in df.iterrows():
        item: Dict[str, Any] = {"timestamp": str(row["timestamp"])}
        for col in CANONICAL_FEATURES:
            m_col = FEATURE_TO_MASK[col]
            if col in observed and float(row.get(m_col, 0.0)) > 0.5:
                item[col] = round(float(row[col]), 3)
            else:
                item[col] = None
        readings.append(item)

    return {
        "client_id": client_id,
        "display_name": client.display_name,
        "data_source": "historical_simulation",
        "is_live_hardware": False,
        "simulation_notice": "Replayed historical dataset observations (not live physical hardware telemetry).",
        "observed_features": sorted(observed),
        "readings": readings,
    }


@router.post("/clients/{client_id}/personalize")
def personalize_client_endpoint(
    client_id: str,
    req: PersonalizeRequest,
    db: Session = Depends(get_db),
    _: User = Depends(require_roles(["admin", "operator"])),
) -> Dict[str, Any]:
    try:
        return personalize_client(db, client_id, epochs=req.epochs, learning_rate=req.learning_rate)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- Federated Learning & Model Versioning ---
@router.post("/federated/train")
def start_federated_training(
    req: FederatedTrainRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    _: User = Depends(require_roles(["admin", "operator"])),
) -> Dict[str, Any]:
    active = db.query(TrainingRun).filter(TrainingRun.status == "running").first()
    if active:
        raise HTTPException(
            status_code=409,
            detail=f"Federated training run '{active.run_id}' is already in progress.",
        )

    run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
    run_row = TrainingRun(
        run_id=run_id,
        status="running",
        num_rounds=req.num_rounds,
        current_round=0,
        local_epochs=req.local_epochs,
        batch_size=req.batch_size,
        learning_rate=req.learning_rate,
        proximal_mu=req.proximal_mu,
        fraction_fit=req.fraction_fit,
    )
    db.add(run_row)
    db.commit()

    background_tasks.add_task(
        run_federated_job_sync,
        run_id=run_id,
        num_rounds=req.num_rounds,
        local_epochs=req.local_epochs,
        batch_size=req.batch_size,
        learning_rate=req.learning_rate,
        proximal_mu=req.proximal_mu,
        fraction_fit=req.fraction_fit,
        client_ids=req.client_ids,
    )
    return {"status": "started", "run_id": run_id, "num_rounds": req.num_rounds}


@router.get("/federated/status")
def get_federated_status(
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> Dict[str, Any]:
    runs = db.query(TrainingRun).order_by(TrainingRun.id.desc()).limit(10).all()
    latest_run = runs[0] if runs else None
    global_trained = (settings.MODELS_DIR / "global" / "latest" / "weights.pt").exists()
    return {
        "global_model_trained": global_trained,
        "latest_run": {
            "run_id": latest_run.run_id,
            "status": latest_run.status,
            "num_rounds": latest_run.num_rounds,
            "current_round": latest_run.current_round,
            "local_epochs": latest_run.local_epochs,
            "batch_size": latest_run.batch_size,
            "learning_rate": latest_run.learning_rate,
            "proximal_mu": latest_run.proximal_mu,
            "error_message": latest_run.error_message,
            "started_at": latest_run.started_at.isoformat() if latest_run.started_at else None,
            "completed_at": latest_run.completed_at.isoformat() if latest_run.completed_at else None,
        }
        if latest_run
        else None,
        "recent_runs": [
            {
                "run_id": r.run_id,
                "status": r.status,
                "num_rounds": r.num_rounds,
                "current_round": r.current_round,
                "started_at": r.started_at.isoformat() if r.started_at else None,
            }
            for r in runs
        ],
    }


@router.get("/federated/rounds")
def get_federated_rounds(
    limit: int = 30,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    rows = db.query(TrainingRound).order_by(TrainingRound.id.desc()).limit(limit).all()
    return [
        {
            "run_id": r.run_id,
            "round_number": r.round_number,
            "version_tag": r.version_tag,
            "participating_clients": r.participating_clients_json,
            "global_test_loss": r.global_test_loss,
            "global_mae": r.global_mae,
            "global_rmse": r.global_rmse,
            "global_r2": r.global_r2,
            "client_metrics": r.client_metrics_json,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in reversed(rows)
    ]


@router.get("/federated/models")
def get_model_versions(
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    rows = db.query(ModelVersion).order_by(ModelVersion.id.desc()).limit(30).all()
    return [
        {
            "version_tag": m.version_tag,
            "model_type": m.model_type,
            "client_id": m.client_id,
            "round_number": m.round_number,
            "metrics": m.metrics_json,
            "is_active": m.is_active,
            "created_at": m.created_at.isoformat() if m.created_at else None,
        }
        for m in rows
    ]


# --- Forecasting & Nutrient Optimization ---
@router.get("/forecast/{client_id}")
def get_forecast(
    client_id: str,
    prefer_personalized: bool = True,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> Dict[str, Any]:
    try:
        return generate_client_forecast(db, client_id, prefer_personalized=prefer_personalized)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/optimize/{client_id}")
def get_optimization(
    client_id: str,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> Dict[str, Any]:
    try:
        return generate_client_optimization(db, client_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# --- Hardware Sensor Ingestion (Future Integration Interface) ---
@router.post("/sensors/ingest")
def ingest_sensor_observation(
    req: SensorIngestRequest,
    db: Session = Depends(get_db),
    _: User = Depends(require_roles(["admin", "operator"])),
) -> Dict[str, Any]:
    ts = pd.to_datetime(req.timestamp, errors="coerce")
    if pd.isna(ts):
        raise HTTPException(status_code=400, detail="Invalid ISO timestamp")

    obs = SensorObservation(
        client_id=req.client_id,
        timestamp=ts.to_pydatetime(),
        source="hardware_ingestion",
        tds_ppm=req.tds_ppm,
        ph=req.ph,
        ec_ms_cm=req.ec_ms_cm,
        water_temp_c=req.water_temp_c,
        air_temp_c=req.air_temp_c,
        humidity_pct=req.humidity_pct,
        light_lux=req.light_lux,
        co2_ppm=req.co2_ppm,
    )
    db.add(obs)
    db.commit()
    return {"status": "ingested", "id": obs.id, "client_id": req.client_id}


# --- Feedback Recording ---
@router.get("/feedback")
def list_feedback(
    client_id: Optional[str] = None,
    limit: int = 50,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> List[Dict[str, Any]]:
    q = db.query(FeedbackRecord)
    if client_id:
        q = q.filter(FeedbackRecord.client_id == client_id)
    rows = q.order_by(FeedbackRecord.id.desc()).limit(limit).all()
    return [
        {
            "id": r.id,
            "client_id": r.client_id,
            "timestamp": r.timestamp,
            "predicted": r.predicted_json,
            "actual": r.actual_json,
            "errors": r.error_json,
            "intervention_taken": r.intervention_taken,
            "notes": r.notes,
            "attribution_note": r.attribution_note,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


@router.post("/feedback")
def record_feedback(
    req: FeedbackCreateRequest,
    db: Session = Depends(get_db),
    _: User = Depends(require_roles(["admin", "operator"])),
) -> Dict[str, Any]:
    errors = compute_prediction_error(req.predicted, req.actual)
    rec = FeedbackRecord(
        client_id=req.client_id,
        timestamp=req.timestamp,
        predicted_json=req.predicted,
        actual_json=req.actual,
        error_json=errors,
        intervention_taken=req.intervention_taken,
        notes=req.notes,
    )
    db.add(rec)
    db.commit()

    c_dir = settings.DATA_DIR / "clients" / req.client_id
    if c_dir.exists():
        append_feedback_to_client_buffer(c_dir, req.timestamp, req.actual)

    return {
        "status": "recorded",
        "id": rec.id,
        "errors": errors,
        "attribution_note": rec.attribution_note,
    }


# --- Analytics & Settings ---
@router.get("/analytics")
def get_analytics(
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> Dict[str, Any]:
    clients = db.query(HydroponicClient).order_by(HydroponicClient.client_id).all()
    rounds = db.query(TrainingRound).order_by(TrainingRound.id.asc()).all()
    latest_round = rounds[-1] if rounds else None

    return {
        "global_metrics": {
            "mae": latest_round.global_mae if latest_round else None,
            "rmse": latest_round.global_rmse if latest_round else None,
            "r2": latest_round.global_r2 if latest_round else None,
            "test_loss": latest_round.global_test_loss if latest_round else None,
            "version": latest_round.version_tag if latest_round else None,
        },
        "per_client_performance": [
            {
                "client_id": c.client_id,
                "display_name": c.display_name,
                "dataset_key": c.dataset_key,
                "mae": c.last_mae,
                "rmse": c.last_rmse,
                "r2": c.last_r2,
            }
            for c in clients
        ],
        "round_progression": [
            {
                "round": r.round_number,
                "version": r.version_tag,
                "global_test_loss": r.global_test_loss,
                "global_mae": r.global_mae,
                "global_rmse": r.global_rmse,
                "global_r2": r.global_r2,
            }
            for r in rounds
        ],
    }


@router.get("/settings")
def get_settings(
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> Dict[str, Any]:
    cfg = db.query(SystemSettings).first()
    if not cfg:
        sync_datasets_and_clients_to_db(db)
        cfg = db.query(SystemSettings).first()
    return {
        "crop_targets": cfg.crop_targets_json if cfg else {},
        "forecast_window_size": cfg.forecast_window_size if cfg else settings.WINDOW_SIZE,
        "forecast_horizon": cfg.forecast_horizon if cfg else settings.FORECAST_HORIZON,
        "resample_freq": cfg.resample_freq if cfg else settings.RESAMPLE_FREQ,
        "fl_config": cfg.fl_config_json if cfg else {},
    }


@router.put("/settings")
def update_settings(
    req: SettingsUpdateRequest,
    db: Session = Depends(get_db),
    _: User = Depends(require_roles(["admin"])),
) -> Dict[str, Any]:
    cfg = db.query(SystemSettings).first()
    if not cfg:
        sync_datasets_and_clients_to_db(db)
        cfg = db.query(SystemSettings).first()
    if req.crop_targets is not None:
        cfg.crop_targets_json = req.crop_targets
    if req.forecast_window_size is not None:
        cfg.forecast_window_size = req.forecast_window_size
    if req.forecast_horizon is not None:
        cfg.forecast_horizon = req.forecast_horizon
    if req.resample_freq is not None:
        cfg.resample_freq = req.resample_freq
    if req.fl_config is not None:
        cfg.fl_config_json = req.fl_config
    db.commit()
    return {"status": "updated"}
