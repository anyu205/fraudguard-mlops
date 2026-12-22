"""Load the serving model from a local ONNX file or the MLflow Model Registry."""

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.serving.config import Settings
from src.serving.predictor import THRESHOLD_METADATA_KEY, OnnxModel
from src.serving.registry import (
    ONNX_ARTIFACT,
    RegistryModel,
    fetch_model,
    fetch_version,
)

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
    """Read an ONNX file, or return None if it is missing."""
    if not settings.model_path.exists():
        return None
    model = OnnxModel(settings.model_path.read_bytes())
    return LoadedModel(
        model=model,
        threshold=float(model.metadata.get(THRESHOLD_METADATA_KEY, DEFAULT_THRESHOLD)),
        model_version=settings.model_version,
        source="local",
    )


def _fetch_with_mlflow(tracking_uri: str, name: str, alias: str) -> RegistryModel:
    """Read a registry that is not behind HTTP (sqlite:///, used by tests).

    Needs MLflow, which the serving image does not install.
    """
    from mlflow import MlflowClient

    client = MlflowClient(tracking_uri=tracking_uri)
    version = client.get_model_version_by_alias(name, alias)
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = client.download_artifacts(version.run_id, ONNX_ARTIFACT, tmp_dir)
        model_bytes = Path(path).read_bytes()
    return RegistryModel(
        version=str(version.version),
        run_tags=client.get_run(version.run_id).data.tags,
        model_bytes=model_bytes,
    )


def _version_label(settings: Settings, version: str) -> str:
    return f"{settings.mlflow_model_name}:v{version}@{settings.mlflow_model_alias}"


def registry_label(settings: Settings) -> str:
    """The ``model_version`` a load from the registry would have now, without loading.

    Raises:
        Exception: The registry is unreachable or the alias is missing.
    """
    name = settings.mlflow_model_name
    alias = settings.mlflow_model_alias
    uri = settings.mlflow_tracking_uri
    if uri.startswith(("http://", "https://")):
        return _version_label(settings, fetch_version(uri, name, alias)["version"])

    from mlflow import MlflowClient

    found = MlflowClient(tracking_uri=uri).get_model_version_by_alias(name, alias)
    return _version_label(settings, str(found.version))


def _load_from_registry(settings: Settings) -> LoadedModel:
    """Resolve the alias in the MLflow Registry and load that version's ONNX file."""
    name = settings.mlflow_model_name
    alias = settings.mlflow_model_alias
    uri = settings.mlflow_tracking_uri
    fetch = fetch_model if uri.startswith(("http://", "https://")) else _fetch_with_mlflow

    found = fetch(uri, name, alias)
    return LoadedModel(
        model=OnnxModel(found.model_bytes),
        threshold=float(
            found.run_tags.get(THRESHOLD_METADATA_KEY, DEFAULT_THRESHOLD)
        ),
        model_version=_version_label(settings, found.version),
        source="mlflow",
    )


def load_serving_model(settings: Settings) -> LoadedModel | None:
    """Load the model chosen by settings.model_source.

    Returns None (degraded mode) when nothing can be loaded; never raises for a missing
    or unreadable file, an unreachable MLflow server or a missing alias.
    """
    try:
        if settings.model_source == "local":
            return _load_local(settings)
        return _load_from_registry(settings)
    except Exception as exc:  # noqa: BLE001 - any failure must degrade, never crash startup
        if settings.model_source == "local":
            logger.warning("Could not load %s: %s", settings.model_path, exc)
        else:
            logger.warning(
                "Could not load models:/%s@%s from %s: %s (a version without %s needs "
                "`make onnx v=N`)",
                settings.mlflow_model_name,
                settings.mlflow_model_alias,
                settings.mlflow_tracking_uri,
                exc,
                ONNX_ARTIFACT,
            )
        return None
