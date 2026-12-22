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
    # Connections kept open per worker process (ignored for SQLite). No overflow: under
    # load, overflow connections are reopened again and again, which costs more than
    # waiting for a free one. Keep processes x db_pool_size below Postgres max_connections.
    db_pool_size: int = 10
    model_path: Path = Path("artifacts/baseline_lgbm.onnx")
    model_version: str = "v1.0.0"

    model_source: Literal["local", "mlflow"] = "local"
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_model_name: str = "fraudguard-lgbm"
    mlflow_model_alias: str = "production"
    # Seconds between checks for a new version behind the alias (MLflow source only).
    # 0 turns it off: the model is then loaded once, at startup.
    model_refresh_seconds: float = 0.0
