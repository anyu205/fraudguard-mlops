from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "sqlite:///./artifacts/fraudguard.db"
    model_path: Path = Path("artifacts/baseline_lgbm.joblib")
    model_version: str = "v1.0.0"

    model_source: Literal["local", "mlflow"] = "local"
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_model_name: str = "fraudguard-lgbm"
    mlflow_model_alias: str = "production"
