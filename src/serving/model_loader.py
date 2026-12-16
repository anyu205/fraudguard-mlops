"""Load the serving model from a local joblib file or the MLflow Model Registry."""

import logging
from dataclasses import dataclass
from typing import Any

import joblib

from src.serving.config import Settings

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.5


@dataclass(frozen=True)
class LoadedModel:
    """A model ready for serving plus the metadata the API must expose."""

    model: Any
    threshold: float
    model_version: str
    source: str


def _load_local(settings: Settings) -> LoadedModel | None:
    """Week 2 behaviour: read a joblib artifact, or return None if it is missing."""
    if not settings.model_path.exists():
        return None
    artifact = joblib.load(settings.model_path)
    return LoadedModel(
        model=artifact["model"],
        threshold=float(artifact["threshold"]),
        model_version=settings.model_version,
        source="local",
    )


def _load_from_registry(settings: Settings) -> LoadedModel:
    """Resolve the alias in the MLflow Registry and load that model version."""
    import mlflow
    import mlflow.lightgbm

    name = settings.mlflow_model_name
    alias = settings.mlflow_model_alias

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = mlflow.MlflowClient(tracking_uri=settings.mlflow_tracking_uri)

    version = client.get_model_version_by_alias(name, alias)
    run = client.get_run(version.run_id)
    threshold = float(run.data.tags.get("decision_threshold", DEFAULT_THRESHOLD))

    model = mlflow.lightgbm.load_model(f"models:/{name}@{alias}")
    return LoadedModel(
        model=model,
        threshold=threshold,
        model_version=f"{name}:v{version.version}@{alias}",
        source="mlflow",
    )


def load_serving_model(settings: Settings) -> LoadedModel | None:
    """Load the model chosen by settings.model_source.

    Returns None (degraded mode) when nothing can be loaded; never raises
    for a missing file, an unreachable MLflow server or a missing alias.
    """
    if settings.model_source == "local":
        return _load_local(settings)
    try:
        return _load_from_registry(settings)
    except Exception as exc:  # noqa: BLE001 - any failure must degrade, never crash startup
        logger.warning(
            "Could not load models:/%s@%s from %s: %s",
            settings.mlflow_model_name,
            settings.mlflow_model_alias,
            settings.mlflow_tracking_uri,
            exc,
        )
        return None
