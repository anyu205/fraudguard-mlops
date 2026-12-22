import time
from pathlib import Path
from types import SimpleNamespace

import mlflow
import numpy as np
import pytest
from prometheus_client import REGISTRY

from src.serving.app import app
from src.serving.config import Settings
from src.serving.model_loader import LoadedModel, load_serving_model
from src.serving.refresh import ModelRefresher
from tests.test_serving import _log_registered_model, _serving_client, _valid_payload

NAME = "fraudguard-lgbm"


def register(tmp_path: Path, uri: str, threshold: str, *, onnx: bool = True) -> str:
    """Add a version and give it @production."""
    version = _log_registered_model(
        uri, (tmp_path / "artifacts").as_uri(), threshold=threshold, with_onnx=onnx
    )
    client = mlflow.MlflowClient(tracking_uri=uri)
    client.set_registered_model_alias(NAME, "production", version)
    return version


def label(version: int) -> str:
    return f"{NAME}:v{version}@production"


def served_info(version: int) -> float | None:
    return REGISTRY.get_sample_value(
        "fraudguard_model_info", {"model_version": label(version)}
    )


def reloads(outcome: str) -> float:
    return REGISTRY.get_sample_value(
        "fraudguard_model_reloads_total", {"outcome": outcome}
    ) or 0.0


def make_refresher(uri: str) -> tuple[ModelRefresher, SimpleNamespace]:
    settings = Settings(
        _env_file=None, model_source="mlflow", mlflow_tracking_uri=uri
    )
    state = SimpleNamespace(serving=load_serving_model(settings))
    return ModelRefresher(settings, state), state


def test_refresh_swaps_model_threshold_and_version_together(
    tmp_path: Path, mlflow_tmp_uri: str
) -> None:
    register(tmp_path, mlflow_tmp_uri, "0.4")
    refresher, state = make_refresher(mlflow_tmp_uri)
    first = state.serving

    assert refresher.check_once() is False
    assert state.serving is first

    register(tmp_path, mlflow_tmp_uri, "0.6")
    successes = reloads("success")

    assert refresher.check_once() is True
    assert (state.serving.model_version, state.serving.threshold) == (label(2), 0.6)
    assert state.serving.model is not first.model
    assert (first.model_version, first.threshold) == (label(1), 0.4)
    assert served_info(2) == 1.0
    assert served_info(1) in (None, 0.0)
    assert reloads("success") == successes + 1


def test_refresh_keeps_the_old_model_on_failure(
    tmp_path: Path, mlflow_tmp_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(tmp_path, mlflow_tmp_uri, "0.4")
    refresher, state = make_refresher(mlflow_tmp_uri)
    first = state.serving
    failures = reloads("failure")

    # A version that cannot be loaded.
    register(tmp_path, mlflow_tmp_uri, "0.6", onnx=False)
    assert refresher.check_once() is False

    # A version that loads but cannot score.
    class Broken:
        def predict_proba(self, features: object) -> np.ndarray:
            raise RuntimeError("wrong input shape")

    monkeypatch.setattr(
        "src.serving.refresh.load_serving_model",
        lambda settings: LoadedModel(Broken(), 0.6, label(2), "mlflow"),
    )
    assert refresher.check_once() is False

    # A registry that does not answer.
    def unreachable(settings: Settings) -> str:
        raise OSError("connection refused")

    monkeypatch.setattr("src.serving.refresh.registry_label", unreachable)
    assert refresher.check_once() is False

    assert state.serving is first
    assert reloads("failure") == failures + 3


def test_a_request_never_mixes_two_versions(
    tmp_path: Path, mlflow_tmp_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model is swapped while a request is inside predict_proba."""
    register(tmp_path, mlflow_tmp_uri, "0.4")

    class SwapsWhileScoring:
        def predict_proba(self, features: object) -> np.ndarray:
            app.state.serving = LoadedModel(object(), 0.9, label(2), "mlflow")
            return np.array([[0.5, 0.5]])

    with _serving_client(tmp_path, monkeypatch, mlflow_tmp_uri) as (client, _):
        app.state.serving = LoadedModel(SwapsWhileScoring(), 0.4, label(1), "mlflow")
        body = client.post("/predict", json=_valid_payload()).json()

    assert (body["model_version"], body["threshold"], body["is_fraud"]) == (
        label(1),
        0.4,
        True,
    )


def test_api_picks_up_a_promotion_without_a_restart(
    tmp_path: Path, mlflow_tmp_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    register(tmp_path, mlflow_tmp_uri, "0.4")
    monkeypatch.setenv("MODEL_REFRESH_SECONDS", "0.05")

    with _serving_client(tmp_path, monkeypatch, mlflow_tmp_uri) as (client, _):
        assert client.get("/health").json()["model_version"] == label(1)
        register(tmp_path, mlflow_tmp_uri, "0.6")
        deadline = time.monotonic() + 20.0
        while client.get("/health").json()["model_version"] != label(2):
            assert time.monotonic() < deadline, "the new version was not loaded"
            time.sleep(0.05)
        assert client.post("/predict", json=_valid_payload()).json()["threshold"] == 0.6


def test_refresh_is_off_by_default() -> None:
    assert Settings(_env_file=None).model_refresh_seconds == 0
