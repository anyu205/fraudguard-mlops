import json
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from lightgbm import LGBMClassifier
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import Session, sessionmaker

import src.serving.database as db_module
from src.features.engineer import build_features
from src.models.onnx_export import convert_to_onnx
from src.serving.app import app
from src.serving.database import PredictionLog, build_engine, get_db, init_db
from src.serving.registry import ONNX_ARTIFACT
from tests.conftest import make_inference_df


def _valid_payload(
    *,
    time_val: float = 100.0,
    amount_val: float = 42.5,
    v1_val: float = -1.25,
) -> dict[str, float]:
    """Build a valid 30-field transaction JSON payload (including negative PCA values)."""
    payload: dict[str, float] = {"Time": time_val, "Amount": amount_val}
    for i in range(1, 29):
        payload[f"V{i}"] = v1_val if i == 1 else float((-1) ** i * 0.1 * i)
    return payload


def _create_dummy_artifact(artifact_path: Path) -> None:
    """Train and save a minimal LightGBM artifact for isolated API testing."""
    df = make_inference_df(n_rows=12)
    y = pd.Series([0, 1] * 6)
    X = build_features(df)
    model = LGBMClassifier(
        n_estimators=2, max_depth=2, min_child_samples=2, random_state=42, verbose=-1
    )
    model.fit(X, y)
    artifact_path.write_bytes(convert_to_onnx(model, threshold=0.5))


@pytest.fixture
def serving_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[TestClient, sessionmaker[Session]]]:
    """Provide a FastAPI TestClient wired to an isolated SQLite DB and dummy model."""
    db_path = tmp_path / "test_serving.db"
    db_url = f"sqlite:///{db_path}"
    test_engine = build_engine(db_url)
    testing_session_local = sessionmaker(
        autocommit=False, autoflush=False, bind=test_engine
    )
    init_db(test_engine)

    model_path = tmp_path / "dummy_model.onnx"
    _create_dummy_artifact(model_path)

    monkeypatch.setenv("MODEL_SOURCE", "local")
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("MODEL_VERSION", "v1-test")
    monkeypatch.setattr(db_module, "engine", test_engine)
    monkeypatch.setattr(db_module, "SessionLocal", testing_session_local)

    def _override_get_db() -> Iterator[Session]:
        db = testing_session_local()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            yield client, testing_session_local
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()


def test_health_returns_ok(
    serving_context: tuple[TestClient, sessionmaker[Session]],
) -> None:
    """GET /health returns ok when both model and database are ready."""
    client, _ = serving_context
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "status": "ok",
        "model_loaded": True,
        "db_connected": True,
        "model_version": "v1-test",
    }


def test_predict_valid_transaction_and_persists_log(
    serving_context: tuple[TestClient, sessionmaker[Session]],
) -> None:
    """POST /predict returns a valid prediction and persists one row to DB."""
    client, session_factory = serving_context
    payload = _valid_payload(time_val=7200.0, amount_val=150.75, v1_val=-2.3)

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["is_fraud"], bool)
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["threshold"] == 0.5
    assert body["model_version"] == "v1-test"
    assert body["latency_ms"] >= 0.0

    with session_factory() as db:
        logs = db.query(PredictionLog).all()
        assert len(logs) == 1
        assert logs[0].input_features["Amount"] == 150.75
        assert logs[0].input_features["V1"] == -2.3
        assert logs[0].fraud_probability == pytest.approx(body["fraud_probability"])
        assert logs[0].is_fraud is body["is_fraud"]
        assert logs[0].model_version == "v1-test"


def test_predict_boundary_amount_zero_succeeds(
    serving_context: tuple[TestClient, sessionmaker[Session]],
) -> None:
    """Zero Time/Amount and negative V-features are accepted without NaN/inf issues."""
    client, _ = serving_context
    payload = _valid_payload(time_val=0.0, amount_val=0.0, v1_val=-4.5)

    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert np.isfinite(response.json()["fraud_probability"])


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: {**p, "Amount": -5.0},
        lambda p: {**p, "Time": -1.0},
        lambda p: {k: v for k, v in p.items() if k != "V1"},
        lambda p: {**p, "unexpected_field": 1.0},
        lambda p: {**p, "V1": "not-a-number"},
    ],
)
def test_predict_invalid_payload_returns_422(
    serving_context: tuple[TestClient, sessionmaker[Session]],
    mutator: object,
) -> None:
    """Invalid payloads return 422 Unprocessable Entity and write nothing to DB."""
    client, session_factory = serving_context
    bad_payload = mutator(_valid_payload())  # type: ignore[operator]

    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422

    with session_factory() as db:
        assert db.query(PredictionLog).count() == 0


def test_predict_returns_503_when_model_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """API degrades gracefully when model artifact is missing on startup."""
    db_url = f"sqlite:///{tmp_path / 'missing_model.db'}"
    test_engine = build_engine(db_url)
    testing_session_local = sessionmaker(
        autocommit=False, autoflush=False, bind=test_engine
    )
    init_db(test_engine)

    monkeypatch.setenv("MODEL_SOURCE", "local")
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "nonexistent.onnx"))
    monkeypatch.setenv("MODEL_VERSION", "v1-missing")
    monkeypatch.setattr(db_module, "engine", test_engine)
    monkeypatch.setattr(db_module, "SessionLocal", testing_session_local)

    def _override_get_db() -> Iterator[Session]:
        db = testing_session_local()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "degraded"
            assert health.json()["model_loaded"] is False

            pred = client.post("/predict", json=_valid_payload())
            assert pred.status_code == 503
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()


def _log_registered_model(
    tracking_uri: str,
    artifact_root: str,
    *,
    threshold: str | None = None,
    with_onnx: bool = True,
) -> str:
    """Log a tiny LGBMClassifier as a new version of fraudguard-lgbm.

    Returns the new version number as a string.
    """
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name("serving-test")
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment("serving-test", artifact_location=artifact_root)
    )

    X = build_features(make_inference_df(n_rows=40))
    y = pd.Series([0, 1] * 20)
    model = LGBMClassifier(
        n_estimators=2, max_depth=2, min_child_samples=2, random_state=42, verbose=-1
    ).fit(X, y)

    with mlflow.start_run(experiment_id=experiment_id):
        if threshold is not None:
            mlflow.set_tag("decision_threshold", threshold)
        info = mlflow.lightgbm.log_model(
            model, name="model", registered_model_name="fraudguard-lgbm"
        )
        if with_onnx:
            onnx_path = Path(tempfile.mkdtemp()) / "model.onnx"
            onnx_path.write_bytes(convert_to_onnx(model, threshold=0.5))
            mlflow.log_artifact(str(onnx_path), artifact_path=ONNX_ARTIFACT.split("/")[0])
    versions = client.search_model_versions("name='fraudguard-lgbm'")
    assert info.model_uri
    return str(max(int(v.version) for v in versions))


@contextmanager
def _serving_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tracking_uri: str
) -> Iterator[tuple[TestClient, sessionmaker[Session]]]:
    """Start the API in MLflow mode with an isolated SQLite prediction DB."""
    db_url = f"sqlite:///{(tmp_path / 'serving.db').as_posix()}"
    test_engine = build_engine(db_url)
    testing_session_local = sessionmaker(
        autocommit=False, autoflush=False, bind=test_engine
    )
    init_db(test_engine)

    monkeypatch.setenv("MODEL_SOURCE", "mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("MLFLOW_MODEL_NAME", "fraudguard-lgbm")
    monkeypatch.setenv("MLFLOW_MODEL_ALIAS", "production")
    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setattr(db_module, "engine", test_engine)
    monkeypatch.setattr(db_module, "SessionLocal", testing_session_local)

    def _override_get_db() -> Iterator[Session]:
        db = testing_session_local()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            yield client, testing_session_local
    finally:
        app.dependency_overrides.clear()
        test_engine.dispose()


def test_serving_loads_production_model_from_mlflow_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mlflow_tmp_uri: str
) -> None:
    """The @production alias is resolved, its threshold tag is used and logged."""
    artifact_root = (tmp_path / "artifacts").as_uri()
    version = _log_registered_model(mlflow_tmp_uri, artifact_root, threshold="0.42")
    mlflow.MlflowClient(tracking_uri=mlflow_tmp_uri).set_registered_model_alias(
        "fraudguard-lgbm", "production", version
    )

    with _serving_client(tmp_path, monkeypatch, mlflow_tmp_uri) as (client, session_factory):
        health = client.get("/health").json()
        assert health["status"] == "ok"
        assert health["model_loaded"] is True
        assert health["model_version"] == "fraudguard-lgbm:v1@production"

        response = client.post("/predict", json=_valid_payload())
        assert response.status_code == 200
        body = response.json()
        assert body["threshold"] == 0.42
        assert body["model_version"] == "fraudguard-lgbm:v1@production"

        with session_factory() as db:
            log = db.query(PredictionLog).one()
            assert log.model_version == "fraudguard-lgbm:v1@production"


def test_serving_degrades_gracefully_when_mlflow_alias_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mlflow_tmp_uri: str
) -> None:
    """An empty registry must not crash startup: /health degraded, /predict 503."""
    with _serving_client(tmp_path, monkeypatch, mlflow_tmp_uri) as (client, _):
        health = client.get("/health").json()
        assert health["status"] == "degraded"
        assert health["model_loaded"] is False

        assert client.post("/predict", json=_valid_payload()).status_code == 503


def test_serving_reloads_new_production_version_on_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mlflow_tmp_uri: str
) -> None:
    """After promoting v2, a fresh startup reports v2 (the model is loaded once)."""
    artifact_root = (tmp_path / "artifacts").as_uri()
    mlflow_client = mlflow.MlflowClient(tracking_uri=mlflow_tmp_uri)
    v1 = _log_registered_model(mlflow_tmp_uri, artifact_root)
    mlflow_client.set_registered_model_alias("fraudguard-lgbm", "production", v1)

    with _serving_client(tmp_path, monkeypatch, mlflow_tmp_uri) as (client, _):
        assert client.get("/health").json()["model_version"] == "fraudguard-lgbm:v1@production"

    v2 = _log_registered_model(mlflow_tmp_uri, artifact_root)
    assert v2 == "2"
    mlflow_client.set_registered_model_alias("fraudguard-lgbm", "production", v2)

    with _serving_client(tmp_path, monkeypatch, mlflow_tmp_uri) as (client, _):
        assert client.get("/health").json()["model_version"] == "fraudguard-lgbm:v2@production"


def test_serving_degrades_when_production_has_no_onnx(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mlflow_tmp_uri: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A version without the ONNX artifact degrades and says how to fix it."""
    artifact_root = (tmp_path / "artifacts").as_uri()
    version = _log_registered_model(mlflow_tmp_uri, artifact_root, with_onnx=False)
    mlflow.MlflowClient(tracking_uri=mlflow_tmp_uri).set_registered_model_alias(
        "fraudguard-lgbm", "production", version
    )

    with _serving_client(tmp_path, monkeypatch, mlflow_tmp_uri) as (client, _):
        assert client.get("/health").json()["model_loaded"] is False
        assert client.get("/ready").status_code == 503
        assert client.get("/live").status_code == 200
    assert "make onnx" in caplog.text


def test_probes_when_model_is_loaded(
    serving_context: tuple[TestClient, sessionmaker[Session]],
) -> None:
    client, _ = serving_context

    assert client.get("/ready").json() == {"status": "ready"}
    assert client.get("/live").json() == {"status": "alive"}


@pytest.mark.parametrize(
    ("field", "raw_value"),
    [
        ("Amount", "NaN"),
        ("Amount", "Infinity"),
        ("Time", "-Infinity"),
        ("V7", "Infinity"),
        ("V7", "null"),
    ],
)
def test_predict_rejects_non_finite_and_null(
    serving_context: tuple[TestClient, sessionmaker[Session]],
    field: str,
    raw_value: str,
) -> None:
    """Pydantic alone enforces what the Pandera inference schema used to check."""
    client, session_factory = serving_context
    payload = _valid_payload()
    payload[field] = "__VALUE__"  # type: ignore[assignment]
    body = json.dumps(payload).replace('"__VALUE__"', raw_value)

    response = client.post(
        "/predict", content=body, headers={"content-type": "application/json"}
    )

    assert response.status_code == 422
    with session_factory() as db:
        assert db.query(PredictionLog).count() == 0


def test_serving_imports_no_training_packages() -> None:
    """The serving image does not install them, so importing one would break it."""
    banned = ["joblib", "lightgbm", "mlflow", "pandas", "pandera", "sklearn", "onnx"]
    banned += ["evidently", "prefect", "scipy"]
    code = (
        "import sys, src.serving.app; "
        f"print([name for name in {banned} if name in sys.modules])"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"


def test_init_db_retries_when_another_process_creates_the_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[object] = []

    def create_all(bind: object) -> None:
        calls.append(bind)
        if len(calls) == 1:
            raise ProgrammingError("CREATE TABLE", {}, Exception("already exists"))

    monkeypatch.setattr(db_module.Base.metadata, "create_all", create_all)
    init_db(build_engine("sqlite://"))

    assert len(calls) == 2
