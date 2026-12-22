"""Fetch a model from the MLflow Registry over its REST API.

The serving image does not install MLflow (it is far larger than everything else), and
serving only needs three read calls.
"""

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass

# Run artifact written by src/models/onnx_export.py.
ONNX_ARTIFACT = "onnx/model.onnx"
# Artifact URI scheme of a tracking server started with --serve-artifacts.
PROXY_SCHEME = "mlflow-artifacts:/"
TIMEOUT_SECONDS = 10.0


@dataclass(frozen=True)
class RegistryModel:
    """An ONNX model and the registry facts serving needs."""

    version: str
    run_tags: dict[str, str]
    model_bytes: bytes


def _get(tracking_uri: str, path: str, **query: str) -> bytes:
    url = f"{tracking_uri.rstrip('/')}/{path}"
    if query:
        url = f"{url}?{urllib.parse.urlencode(query)}"
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        return response.read()


def fetch_version(tracking_uri: str, model_name: str, alias: str) -> dict[str, str]:
    """Return the model version (``version``, ``run_id``, ...) that holds ``alias``.

    Raises:
        urllib.error.URLError: The server is unreachable or the alias is missing.
    """
    body = _get(
        tracking_uri,
        "api/2.0/mlflow/registered-models/alias",
        name=model_name,
        alias=alias,
    )
    return json.loads(body)["model_version"]


def fetch_model(tracking_uri: str, model_name: str, alias: str) -> RegistryModel:
    """Download the ONNX model of the version that holds ``alias``.

    Args:
        tracking_uri: http(s) URL of an MLflow server that serves artifacts.
        model_name: Registered model name.
        alias: Registry alias, for example ``production``.

    Returns:
        The version, its run tags and the ONNX bytes.

    Raises:
        urllib.error.URLError: The server is unreachable, or the alias or file is missing.
        ValueError: The server does not proxy the artifacts.
    """
    found = fetch_version(tracking_uri, model_name, alias)
    run = json.loads(
        _get(tracking_uri, "api/2.0/mlflow/runs/get", run_id=found["run_id"])
    )["run"]

    artifact_uri = run["info"]["artifact_uri"]
    if not artifact_uri.startswith(PROXY_SCHEME):
        raise ValueError(
            f"Cannot download from {artifact_uri}: the server must use --serve-artifacts"
        )
    path = f"{artifact_uri.removeprefix(PROXY_SCHEME).strip('/')}/{ONNX_ARTIFACT}"
    model_bytes = _get(
        tracking_uri, f"api/2.0/mlflow-artifacts/artifacts/{urllib.parse.quote(path)}"
    )
    tags = {tag["key"]: tag["value"] for tag in run["data"].get("tags", [])}
    return RegistryModel(
        version=str(found["version"]), run_tags=tags, model_bytes=model_bytes
    )
