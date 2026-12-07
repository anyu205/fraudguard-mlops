from collections.abc import Iterator
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from lightgbm import LGBMClassifier
from sqlalchemy.orm import Session, sessionmaker

import src.serving.database as db_module
from src.features.engineer import FEATURE_COLUMNS, build_features
from src.serving.app import app
from src.serving.database import PredictionLog, build_engine, get_db, init_db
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
    joblib.dump(
        {
            "model": model,
            "feature_columns": list(FEATURE_COLUMNS),
            "threshold": 0.5,
            "metrics": {"pr_auc": 1.0},
        },
        artifact_path,
    )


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

    model_path = tmp_path / "dummy_model.joblib"
    _create_dummy_artifact(model_path)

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

    monkeypatch.setenv("DATABASE_URL", db_url)
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "nonexistent.joblib"))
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
