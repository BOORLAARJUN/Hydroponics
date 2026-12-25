"""Application configuration via environment variables."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    DATABASE_URL: str = "postgresql://fedhydro:fedhydro_secret_change_me@localhost:5432/fedhydro_db"
    SECRET_KEY: str = "change_this_to_a_long_random_secret_key_in_production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 1440

    DEFAULT_ADMIN_USERNAME: str = "admin"
    DEFAULT_ADMIN_PASSWORD: str = "admin123_change_me"
    DEFAULT_OPERATOR_USERNAME: str = "operator"
    DEFAULT_OPERATOR_PASSWORD: str = "operator123_change_me"

    DATA_DIR: Path = Path("./data")
    MODELS_DIR: Path = Path("./models")
    RESAMPLE_FREQ: str = "15min"
    WINDOW_SIZE: int = 12
    FORECAST_HORIZON: int = 4

    FL_NUM_ROUNDS: int = 5
    FL_LOCAL_EPOCHS: int = 3
    FL_BATCH_SIZE: int = 32
    FL_LEARNING_RATE: float = 0.001
    FEDPROX_MU: float = 0.01


settings = Settings()
