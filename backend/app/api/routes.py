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
    CropCycle,
    DatasetRecord,
    FeedbackRecord,
    HydroponicClient,
    ModelVersion,
    NutrientAction,
    NutrientRecommendation,
    SensorObservation,
    SystemSettings,
    TrainingRound,
    TrainingRun,
    User,
)
from backend.app.schemas import (
    CropCycleCreateRequest,
    CropStageUpdateRequest,
    CropStageTargetsUpdateRequest,
    FederatedTrainRequest,
    FeedbackCreateRequest,
    HarvestFeedbackRequest,
    NutrientActionCreateRequest,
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
from backend.app.services.environment_service import forecast_environment
from ml.datasets.downloader import import_manual_dataset
from ml.datasets.schema import CANONICAL_FEATURES, FEATURE_TO_MASK
from ml.optimization.feedback import append_feedback_to_client_buffer, compute_prediction_error
from ml.optimization.optimizer import CROP_TARGET_DEFAULTS
from ml.vision.plant_features import extract_plant_image_features

router = APIRouter(prefix="/api")


@router.get("/environmental/forecast")
def get_environmental_forecast(
    stream: str = "inside_station_1",
    _: User = Depends(get_current_user),
) -> Dict[str, Any]:
    """Forecast IoT4Lettuce climate variables from the saved environmental GRU."""
    data_root = settings.DATA_DIR / "raw" / "IoT4Lettuce" / "IoT4Lettuce"
    bundle_dir = settings.MODELS_DIR / "environmental" / "iot4lettuce_gru"
    try:
        return forecast_environment(data_root, bundle_dir, stream)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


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
    result = [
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
    iot_root = settings.DATA_DIR / "raw" / "IoT4Lettuce" / "IoT4Lettuce"
    if iot_root.is_dir():
        result.append(
            {
                "key": "iot4lettuce",
                "name": "IoT4Lettuce lettuce phenotyping dataset",
                "doi": "Not recorded locally",
                "url": "",
                "license_name": "Unverified in local source folder",
                "status": "present; environmental GRU trained",
                "available_features": [
                    "air_temp_c", "humidity_pct", "par_umol_m2_s",
                    "plant_morphology", "plant_phenology", "spectral_measurements",
                ],
                "sampling_notes": "One greenhouse experiment, 2024-08-22 to 2024-10-03; mixed sensor and phenotyping cadences.",
                "limitations": "No verified pH, EC, or TDS time series. Not currently used by the nutrient forecasting pipeline.",
            }
        )
    return result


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
    clients = (
        db.query(HydroponicClient)
        .filter(HydroponicClient.status == "ready")
        .order_by(HydroponicClient.client_id)
        .all()
    )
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
    cycle_id: Optional[int] = None,
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
) -> Dict[str, Any]:
    try:
        return generate_client_optimization(db, client_id, cycle_id=cycle_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _cycle_payload(row: CropCycle) -> Dict[str, Any]:
    return {
        "id": row.id, "client_id": row.client_id, "crop_type": row.crop_type,
        "planted_at": row.planted_at, "expected_days": row.expected_days,
        "target_yield_kg": row.target_yield_kg, "current_stage": row.current_stage,
        "stage_targets": row.stage_targets_json or {}, "status": row.status,
        "latest_photo": row.latest_photo_json or {}, "harvest": row.harvest_json or {},
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


@router.get("/crop-cycles")
def list_crop_cycles(client_id: Optional[str] = None, db: Session = Depends(get_db),
                     _: User = Depends(get_current_user)) -> List[Dict[str, Any]]:
    query = db.query(CropCycle)
    if client_id:
        query = query.filter(CropCycle.client_id == client_id)
    return [_cycle_payload(row) for row in query.order_by(CropCycle.id.desc()).limit(100).all()]


@router.post("/crop-cycles")
def create_crop_cycle(req: CropCycleCreateRequest, db: Session = Depends(get_db),
                      _: User = Depends(require_roles(["admin", "operator"]))) -> Dict[str, Any]:
    client = db.query(HydroponicClient).filter(HydroponicClient.client_id == req.client_id).first()
    if client is None:
        raise HTTPException(status_code=404, detail="Unknown hydroponic client")
    try:
        planted = datetime.fromisoformat(req.planted_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="planted_at must be an ISO date or timestamp") from exc
    base = CROP_TARGET_DEFAULTS.get(
        req.crop_type, CROP_TARGET_DEFAULTS.get(client.crop_type, CROP_TARGET_DEFAULTS["Lettuce (Hydroponic)"])
    )
    from dataclasses import asdict
    base_dict = asdict(base)
    base_dict.pop("crop_type", None)
    profiles = {}
    for stage, factor in (("seedling", 0.70), ("vegetative", 0.85), ("maturing", 1.0), ("harvest_ready", 1.0)):
        profiles[stage] = {
            "tds_min": base.tds_min * factor, "tds_max": base.tds_max * factor,
            "ph_min": base.ph_min, "ph_max": base.ph_max,
            "ec_min": base.ec_min * factor, "ec_max": base.ec_max * factor,
        }
    profiles.update(req.stage_targets or {})
    row = CropCycle(client_id=req.client_id, crop_type=req.crop_type, planted_at=planted.isoformat(),
                    expected_days=req.expected_days, target_yield_kg=req.target_yield_kg,
                    stage_targets_json=profiles)
    db.add(row)
    db.commit()
    db.refresh(row)
    return _cycle_payload(row)


@router.post("/crop-cycles/{cycle_id}/photos")
async def analyze_crop_photo(cycle_id: int, image: UploadFile = File(...), db: Session = Depends(get_db),
                             _: User = Depends(require_roles(["admin", "operator"]))) -> Dict[str, Any]:
    row = db.query(CropCycle).filter(CropCycle.id == cycle_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Crop cycle not found")
    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, or WebP plant photo")
    raw = await image.read(10 * 1024 * 1024 + 1)
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Plant photos must be 10 MB or smaller")
    try:
        from io import BytesIO
        from PIL import Image
        im = Image.open(BytesIO(raw))
        image_features = extract_plant_image_features(im)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Could not read image") from exc
    fraction = float(image_features["plant_green_fraction"])
    suggestion = "seedling" if fraction < 0.18 else "vegetative" if fraction < 0.48 else "maturing"
    result = {"filename": Path(image.filename or "plant-photo").name, **image_features,
              "suggested_stage": suggestion, "confidence": "low", "requires_user_confirmation": True,
              "method": "segmented foreground and green-pixel growth proxies; not a trained crop-stage vision model"}
    row.latest_photo_json = result
    db.commit()
    return result


@router.post("/crop-cycles/{cycle_id}/stage")
def confirm_crop_stage(cycle_id: int, req: CropStageUpdateRequest, db: Session = Depends(get_db),
                       _: User = Depends(require_roles(["admin", "operator"]))) -> Dict[str, Any]:
    stage = req.stage.strip().lower()
    if stage not in {"seedling", "vegetative", "maturing", "harvest_ready"}:
        raise HTTPException(status_code=422, detail="stage must be seedling, vegetative, maturing, or harvest_ready")
    row = db.query(CropCycle).filter(CropCycle.id == cycle_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Crop cycle not found")
    row.current_stage = stage
    db.commit()
    return _cycle_payload(row)


@router.put("/crop-cycles/{cycle_id}/stage-targets")
def update_crop_stage_targets(cycle_id: int, req: CropStageTargetsUpdateRequest, db: Session = Depends(get_db),
                              _: User = Depends(require_roles(["admin", "operator"]))) -> Dict[str, Any]:
    required = {"tds_min", "tds_max", "ph_min", "ph_max", "ec_min", "ec_max"}
    if req.stage not in {"seedling", "vegetative", "maturing", "harvest_ready"} or set(req.targets) != required:
        raise HTTPException(status_code=422, detail="Provide a valid stage and all six target bounds")
    t = req.targets
    if not (0 <= t["tds_min"] < t["tds_max"] <= 5000 and 0 <= t["ph_min"] < t["ph_max"] <= 14
            and 0 <= t["ec_min"] < t["ec_max"] <= 10):
        raise HTTPException(status_code=422, detail="Target bands must have valid increasing TDS, pH, and EC bounds")
    row = db.query(CropCycle).filter(CropCycle.id == cycle_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Crop cycle not found")
    profiles = dict(row.stage_targets_json or {})
    profiles[req.stage] = {key: float(value) for key, value in t.items()}
    row.stage_targets_json = profiles
    db.commit()
    return _cycle_payload(row)


@router.post("/crop-cycles/{cycle_id}/harvest")
def record_harvest(cycle_id: int, req: HarvestFeedbackRequest, db: Session = Depends(get_db),
                   _: User = Depends(require_roles(["admin", "operator"]))) -> Dict[str, Any]:
    row = db.query(CropCycle).filter(CropCycle.id == cycle_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Crop cycle not found")
    yield_ratio = min(1.0, req.yield_kg / row.target_yield_kg) if row.target_yield_kg else 0.5
    duration_score = max(0.0, 1.0 - abs(req.actual_days - row.expected_days) / max(1, row.expected_days))
    score = 0.5 * yield_ratio + 0.3 * ((req.quality_score - 1) / 4) + 0.2 * duration_score
    targets = row.stage_targets_json or {}
    stage_targets = {}
    for stage, values in targets.items():
        stage_targets[stage] = {
            "tds_mid": (float(values["tds_min"]) + float(values["tds_max"])) / 2,
            "ec_mid": (float(values["ec_min"]) + float(values["ec_max"])) / 2,
            "ph_mid": (float(values["ph_min"]) + float(values["ph_max"])) / 2,
        }
    row.harvest_json = {"yield_kg": req.yield_kg, "quality_score": req.quality_score,
                        "actual_days": req.actual_days, "outcome_score": round(score, 4),
                        "notes": req.notes, "stage_targets_used": stage_targets,
                        "recorded_at": datetime.now(timezone.utc).isoformat()}
    row.status = "harvested"
    db.commit()
    return _cycle_payload(row)


@router.get("/nutrient-actions")
def list_nutrient_actions(client_id: str, cycle_id: Optional[int] = None, limit: int = 100,
                          db: Session = Depends(get_db),
                          _: User = Depends(get_current_user)) -> List[Dict[str, Any]]:
    query = db.query(NutrientAction).filter(NutrientAction.client_id == client_id)
    if cycle_id is not None:
        query = query.filter(NutrientAction.cycle_id == cycle_id)
    return [{
        "id": row.id, "client_id": row.client_id, "cycle_id": row.cycle_id,
        "action_type": row.action_type, "amount_ml": row.amount_ml,
        "stock_name": row.stock_name, "stock_concentration": row.stock_concentration,
        "reservoir_volume_l": row.reservoir_volume_l,
        "pre_action": row.pre_action_json or {}, "post_action": row.post_action_json or {},
        "wait_minutes": row.wait_minutes, "notes": row.notes,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    } for row in query.order_by(NutrientAction.id.desc()).limit(max(1, min(limit, 500))).all()]


@router.post("/nutrient-actions")
def record_nutrient_action(req: NutrientActionCreateRequest, db: Session = Depends(get_db),
                           _: User = Depends(require_roles(["admin", "operator"]))) -> Dict[str, Any]:
    client = db.query(HydroponicClient).filter(HydroponicClient.client_id == req.client_id).first()
    if client is None:
        raise HTTPException(status_code=404, detail="Unknown hydroponic client")
    if req.cycle_id is not None:
        cycle = db.query(CropCycle).filter(
            CropCycle.id == req.cycle_id, CropCycle.client_id == req.client_id
        ).first()
        if cycle is None:
            raise HTTPException(status_code=404, detail="Crop cycle not found for this client")
    row = NutrientAction(
        client_id=req.client_id, cycle_id=req.cycle_id, action_type=req.action_type,
        amount_ml=req.amount_ml, stock_name=req.stock_name,
        stock_concentration=req.stock_concentration,
        reservoir_volume_l=req.reservoir_volume_l,
        pre_action_json=req.pre_action, post_action_json=req.post_action,
        wait_minutes=req.wait_minutes, notes=req.notes, source="operator",
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return {"id": row.id, "status": "recorded", "message": "Action stored for future response analysis; no dosing was triggered."}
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
