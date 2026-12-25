"""Pydantic schemas for FastAPI request/response validation."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str


class UserOut(BaseModel):
    username: str
    role: str
    is_active: bool


class FederatedTrainRequest(BaseModel):
    num_rounds: int = Field(default=5, ge=1, le=50)
    local_epochs: int = Field(default=3, ge=1, le=20)
    batch_size: int = Field(default=32, ge=8, le=256)
    learning_rate: float = Field(default=0.001, gt=0.0, le=0.1)
    proximal_mu: float = Field(default=0.01, ge=0.0, le=1.0)
    fraction_fit: float = Field(default=1.0, gt=0.0, le=1.0)
    client_ids: Optional[List[str]] = None


class PersonalizeRequest(BaseModel):
    epochs: int = Field(default=3, ge=1, le=20)
    learning_rate: float = Field(default=0.0005, gt=0.0, le=0.05)


class SensorIngestRequest(BaseModel):
    client_id: str
    timestamp: str
    tds_ppm: Optional[float] = Field(default=None, ge=0.0, le=5000.0)
    ph: Optional[float] = Field(default=None, ge=0.0, le=14.0)
    ec_ms_cm: Optional[float] = Field(default=None, ge=0.0, le=10.0)
    water_temp_c: Optional[float] = Field(default=None, ge=0.0, le=50.0)
    air_temp_c: Optional[float] = Field(default=None, ge=-10.0, le=60.0)
    humidity_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    light_lux: Optional[float] = Field(default=None, ge=0.0, le=200000.0)
    co2_ppm: Optional[float] = Field(default=None, ge=200.0, le=5000.0)


class FeedbackCreateRequest(BaseModel):
    client_id: str
    timestamp: str
    predicted: Dict[str, Optional[float]]
    actual: Dict[str, Optional[float]]
    intervention_taken: str = "NONE"
    notes: str = ""


class SettingsUpdateRequest(BaseModel):
    crop_targets: Optional[Dict[str, Dict[str, float]]] = None
    forecast_window_size: Optional[int] = Field(default=None, ge=4, le=96)
    forecast_horizon: Optional[int] = Field(default=None, ge=1, le=24)
    resample_freq: Optional[str] = None
    fl_config: Optional[Dict[str, Any]] = None
