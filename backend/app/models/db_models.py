"""SQLAlchemy ORM models for PostgreSQL persistence."""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, Float, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="operator", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class DatasetRecord(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    key: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    doi: Mapped[str] = mapped_column(String(128), nullable=False)
    url: Mapped[str] = mapped_column(String(512), nullable=False)
    license_name: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="pending", nullable=False)
    available_features_json: Mapped[list] = mapped_column(JSON, default=list)
    sampling_notes: Mapped[str] = mapped_column(Text, default="")
    limitations: Mapped[str] = mapped_column(Text, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class HydroponicClient(Base):
    __tablename__ = "hydroponic_clients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    client_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(128), nullable=False)
    is_simulated: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    dataset_key: Mapped[str] = mapped_column(String(64), nullable=False)
    crop_type: Mapped[str] = mapped_column(String(64), nullable=False)
    observed_features_json: Mapped[list] = mapped_column(JSON, default=list)
    total_rows: Mapped[int] = mapped_column(Integer, default=0)
    train_rows: Mapped[int] = mapped_column(Integer, default=0)
    val_rows: Mapped[int] = mapped_column(Integer, default=0)
    test_rows: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(32), default="ready")
    last_mae: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    last_rmse: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    last_r2: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class TrainingRun(Base):
    __tablename__ = "training_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    run_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="running", nullable=False)
    num_rounds: Mapped[int] = mapped_column(Integer, default=5)
    current_round: Mapped[int] = mapped_column(Integer, default=0)
    local_epochs: Mapped[int] = mapped_column(Integer, default=3)
    batch_size: Mapped[int] = mapped_column(Integer, default=32)
    learning_rate: Mapped[float] = mapped_column(Float, default=0.001)
    proximal_mu: Mapped[float] = mapped_column(Float, default=0.01)
    fraction_fit: Mapped[float] = mapped_column(Float, default=1.0)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class TrainingRound(Base):
    __tablename__ = "training_rounds"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    run_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    round_number: Mapped[int] = mapped_column(Integer, nullable=False)
    version_tag: Mapped[str] = mapped_column(String(96), index=True, nullable=False)
    participating_clients_json: Mapped[list] = mapped_column(JSON, default=list)
    global_test_loss: Mapped[float] = mapped_column(Float, nullable=False)
    global_mae: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    global_rmse: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    global_r2: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    client_metrics_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    version_tag: Mapped[str] = mapped_column(String(96), unique=True, index=True, nullable=False)
    model_type: Mapped[str] = mapped_column(String(32), default="global", nullable=False)
    client_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    round_number: Mapped[int] = mapped_column(Integer, default=0)
    bundle_path: Mapped[str] = mapped_column(String(512), nullable=False)
    metrics_json: Mapped[dict] = mapped_column(JSON, default=dict)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class SensorObservation(Base):
    __tablename__ = "sensor_observations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    client_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True, nullable=False)
    source: Mapped[str] = mapped_column(String(64), default="hardware_ingestion", nullable=False)
    tds_ppm: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ph: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ec_ms_cm: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    water_temp_c: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    air_temp_c: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    humidity_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    light_lux: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    co2_ppm: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class ForecastRecord(Base):
    __tablename__ = "forecasts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    client_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    model_version: Mapped[str] = mapped_column(String(96), nullable=False)
    horizon_steps: Mapped[int] = mapped_column(Integer, default=4)
    step_minutes: Mapped[int] = mapped_column(Integer, default=15)
    forecast_json: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class NutrientRecommendation(Base):
    __tablename__ = "nutrient_recommendations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    client_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    crop_type: Mapped[str] = mapped_column(String(64), nullable=False)
    overall_status: Mapped[str] = mapped_column(String(32), nullable=False)
    recommendations_json: Mapped[list] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class FeedbackRecord(Base):
    __tablename__ = "feedback_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    client_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    timestamp: Mapped[str] = mapped_column(String(64), nullable=False)
    predicted_json: Mapped[dict] = mapped_column(JSON, default=dict)
    actual_json: Mapped[dict] = mapped_column(JSON, default=dict)
    error_json: Mapped[dict] = mapped_column(JSON, default=dict)
    intervention_taken: Mapped[str] = mapped_column(String(128), default="NONE")
    notes: Mapped[str] = mapped_column(Text, default="")
    attribution_note: Mapped[str] = mapped_column(
        Text,
        default="Intervention outcome attribution requires sufficient post-intervention observations.",
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class SystemSettings(Base):
    __tablename__ = "system_settings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    crop_targets_json: Mapped[dict] = mapped_column(JSON, default=dict)
    forecast_window_size: Mapped[int] = mapped_column(Integer, default=12)
    forecast_horizon: Mapped[int] = mapped_column(Integer, default=4)
    resample_freq: Mapped[str] = mapped_column(String(16), default="15min")
    fl_config_json: Mapped[dict] = mapped_column(JSON, default=dict)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class CropCycle(Base):
    """Software crop-cycle journal; photos and harvests support stage-aware targets."""
    __tablename__ = "crop_cycles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    client_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    crop_type: Mapped[str] = mapped_column(String(128), nullable=False)
    planted_at: Mapped[str] = mapped_column(String(32), nullable=False)
    expected_days: Mapped[int] = mapped_column(Integer, nullable=False)
    target_yield_kg: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    current_stage: Mapped[str] = mapped_column(String(32), default="seedling", nullable=False)
    stage_targets_json: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(32), default="active", nullable=False)
    latest_photo_json: Mapped[dict] = mapped_column(JSON, default=dict)
    harvest_json: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class NutrientAction(Base):
    """Operator-confirmed dosing/intervention record for later local response modeling."""
    __tablename__ = "nutrient_actions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    client_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    cycle_id: Mapped[Optional[int]] = mapped_column(Integer, index=True, nullable=True)
    action_type: Mapped[str] = mapped_column(String(32), nullable=False)
    amount_ml: Mapped[float] = mapped_column(Float, nullable=False)
    stock_name: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    stock_concentration: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    reservoir_volume_l: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    pre_action_json: Mapped[dict] = mapped_column(JSON, default=dict)
    post_action_json: Mapped[dict] = mapped_column(JSON, default=dict)
    wait_minutes: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    notes: Mapped[str] = mapped_column(Text, default="")
    source: Mapped[str] = mapped_column(String(32), default="operator", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
