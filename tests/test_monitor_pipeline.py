from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from mlflow import MlflowClient
from prefect.testing.utilities import prefect_test_harness
from sqlalchemy.orm import Session

from pipelines import monitor_pipeline as monitor
from pipelines.train_pipeline import train_pipeline
from scripts import evaluate_gate
from src.data_versioning.dataset import DataVersionMismatchError
from src.features.core import RAW_COLUMNS
from src.models.evaluation_gate import ModelScore
from src.serving.database import PredictionLog, build_engine, init_db
from tests.conftest import GATE_MODEL_NAME as MODEL_NAME
from tests.conftest import make_inference_df

WINDOW = 100


@pytest.fixture(scope="module", autouse=True)
def prefect_backend() -> Iterator[None]:
    """Run flows against a temporary Prefect server, never a real one."""
    with prefect_test_harness(server_startup_timeout=120):
        yield


def make_split(path: Path, start: float, shift: float = 0.0, seed: int = 0) -> Path:
    """300 labelled rows, 100 s apart; every 10th is fraud and has a large V1."""
    df = make_inference_df(300)
    rng = np.random.default_rng(seed)
    for i in range(1, 29):
        df[f"V{i}"] = rng.normal(0.0, 1.0, len(df))
    df["Time"] = start + 100.0 * np.arange(len(df))
    df["Class"] = (np.arange(len(df)) % 10 == 5).astype(int)
    df["V1"] = np.where(df["Class"] == 1, 6.0, -1.0)
    df[["V2", "V3", "V4"]] += shift
    df.to_parquet(path, index=False)
    return path


def write_log(url: str, rows: pd.DataFrame) -> None:
    """Fill the prediction log the way the API does."""
    engine = build_engine(url)
    init_db(engine)
    with Session(engine) as db:
        db.add_all(
            PredictionLog(
                input_features={name: float(row[name]) for name in RAW_COLUMNS},
                fraud_probability=0.0,
                is_fraud=False,
                threshold=0.5,
                model_version="test",
                latency_ms=1.0,
            )
            for _, row in rows.iterrows()
        )
        db.commit()
    engine.dispose()


@pytest.fixture
def world(
    gate_config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    """Splits, a config with a drift section, a model in production and no real DVC."""
    monkeypatch.delenv("MONITOR_DATABASE_URL", raising=False)
    v1 = make_split(tmp_path / "v1.parquet", start=0.0, seed=1)
    v2 = make_split(tmp_path / "v2.parquet", start=40_000.0, seed=2)
    # Starts inside v2, like the drift split after its time shift.
    new = make_split(tmp_path / "new.parquet", start=30_000.0, shift=5.0, seed=3)

    cfg = yaml.safe_load(gate_config.read_text(encoding="utf-8"))
    data_path = Path(cfg["data"]["input_path"])
    pd.concat([pd.read_parquet(v1), pd.read_parquet(v2)]).to_parquet(
        data_path, index=False
    )
    cfg["drift"] = {
        "reference_path": str(v1),
        "base_parts": [str(v1), str(v2)],
        "new_batch_path": str(new),
        "key_features": ["V2", "V3", "V4", "V5"],
        "window": WINDOW,
        "share_threshold": 0.3,
        "min_distance": 0.4,
        "null_quantile": 0.95,
        "retrain_train_ratio": 0.9,
        "database_url": f"sqlite:///{(tmp_path / 'log.db').as_posix()}",
        "report_dir": str(tmp_path / "out" / "drift_reports"),
    }
    gate_config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert train_pipeline(config_path=gate_config).status == "promoted"

    dvc_calls: list[list[str]] = []
    monkeypatch.setattr(
        monitor, "run_dvc", lambda command, path: dvc_calls.append([command, str(path)])
    )
    return {
        "config": gate_config,
        "url": cfg["drift"]["database_url"],
        "data": data_path,
        "new": pd.read_parquet(new),
        "normal": pd.read_parquet(v1),
        "mlflow": cfg["mlflow"]["tracking_uri"],
        "dvc": dvc_calls,
    }


def fake_gate(monkeypatch: pytest.MonkeyPatch, scores: dict[str, float]) -> None:
    monkeypatch.setattr(
        evaluate_gate,
        "score_model",
        lambda version, *args: ModelScore(version, scores[version], 1.0),
    )


def production(world: dict[str, Any]) -> str:
    client = MlflowClient(tracking_uri=world["mlflow"])
    return str(client.get_registered_model(MODEL_NAME).aliases["production"])


def versions(world: dict[str, Any]) -> int:
    return len(MlflowClient(tracking_uri=world["mlflow"]).search_model_versions())


def test_too_few_predictions_do_nothing(world: dict[str, Any]) -> None:
    write_log(world["url"], world["new"].head(WINDOW - 1))

    result = monitor.monitor_pipeline(config_path=world["config"])

    assert (result.status, result.rows, result.drift) == (
        "not_enough_data",
        WINDOW - 1,
        None,
    )
    assert world["dvc"] == []


def test_normal_traffic_is_reported_and_nothing_else_happens(
    world: dict[str, Any],
) -> None:
    before = world["data"].read_bytes()
    write_log(world["url"], world["normal"].sample(WINDOW, random_state=0))

    result = monitor.monitor_pipeline(config_path=world["config"])

    assert result.status == "no_drift"
    assert result.report_path is not None and result.report_path.stat().st_size > 0
    assert world["data"].read_bytes() == before
    assert (world["dvc"], versions(world)) == ([], 1)


def test_only_the_latest_window_counts(world: dict[str, Any]) -> None:
    write_log(world["url"], world["new"].head(WINDOW))
    write_log(world["url"], world["normal"].sample(WINDOW, random_state=0))

    assert monitor.monitor_pipeline(config_path=world["config"]).status == "no_drift"


@pytest.mark.parametrize(
    ("new_score", "status", "in_production"),
    [(0.9, "promoted", "2"), (0.5, "rejected", "1")],
)
def test_drift_retrains_once_and_the_gate_decides(
    world: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    new_score: float,
    status: str,
    in_production: str,
) -> None:
    fake_gate(monkeypatch, {"1": 0.7, "2": new_score})
    write_log(world["url"], world["new"].head(WINDOW))

    result = monitor.monitor_pipeline(config_path=world["config"])

    assert result.status == status
    assert result.pipeline is not None and result.pipeline.model_version == "2"
    assert result.pipeline.data_md5 == result.data_md5
    assert (production(world), versions(world)) == (in_production, 2)
    data = pd.read_parquet(world["data"])
    assert len(data) == 900 and data["Time"].is_monotonic_increasing
    assert [call[0] for call in world["dvc"]] == ["add", "push"]
    assert not world["data"].with_name("retrain_candidate.parquet").exists()

    # The same drift again: reported, but this data has been used already.
    again = monitor.monitor_pipeline(config_path=world["config"])

    assert (again.status, again.data_md5) == ("already_tried", result.data_md5)
    assert again.drift is not None and again.drift.drifted
    assert (versions(world), len(world["dvc"])) == (2, 2)


def test_unversioned_data_is_never_overwritten(tmp_path: Path) -> None:
    data = tmp_path / "data.parquet"
    data.write_bytes(b"changed by hand")
    data.with_name("data.parquet.dvc").write_text(
        f"outs:\n- md5: {'0' * 32}\n  path: data.parquet\n", encoding="utf-8"
    )
    candidate = tmp_path / "candidate.parquet"
    candidate.write_bytes(b"new")

    with pytest.raises(DataVersionMismatchError):
        monitor.publish_data.fn(candidate, data)

    assert data.read_bytes() == b"changed by hand"
