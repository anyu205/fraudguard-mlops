from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

GATE_MODEL_NAME = "gate-model"


def make_inference_df(n_rows: int = 6) -> pd.DataFrame:
    """Create a small valid synthetic inference DataFrame with 30 schema columns."""
    rng = np.random.default_rng(42)
    times = np.array([0.0, 7200.0, 43200.0, 86399.0, 90000.0, 120000.0])[:n_rows]
    if n_rows > len(times):
        times = np.linspace(0.0, 150000.0, n_rows)

    amounts = np.array([0.0, 25.5, 100.0, 250.75, 15.0, 500.0])[:n_rows]
    if n_rows > len(amounts):
        amounts = rng.uniform(0.0, 500.0, size=n_rows).round(2)

    data: dict[str, np.ndarray] = {"Time": times}
    for i in range(1, 29):
        data[f"V{i}"] = rng.normal(0.0, 1.0, size=n_rows)
    data["Amount"] = amounts
    return pd.DataFrame(data)


@pytest.fixture
def valid_inference_df() -> pd.DataFrame:
    """Return a valid synthetic inference DataFrame (no Class column)."""
    return make_inference_df()


@pytest.fixture
def valid_training_df(valid_inference_df: pd.DataFrame) -> pd.DataFrame:
    """Return a valid synthetic training DataFrame with binary Class labels."""
    df = valid_inference_df.copy()
    df["Class"] = [0, 1, 0, 1, 0, 0]
    return df


@pytest.fixture
def mlflow_tmp_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Return a throwaway SQLite MLflow tracking URI isolated from any real server."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    return f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"


@pytest.fixture
def gate_config(tmp_path: Path, mlflow_tmp_uri: str) -> Path:
    """Write a separable dataset and a config with a very loose latency limit."""
    df = make_inference_df(n_rows=80)
    df["Class"] = 0
    df.loc[[5, 15, 25, 35, 45, 55, 62, 68, 74, 78], "Class"] = 1
    df["V1"] = df["Class"].map({0: -1.0, 1: 6.0})
    data_path = tmp_path / "transactions.parquet"
    df.to_parquet(data_path, index=False)

    cfg = {
        "data": {
            "input_path": str(data_path),
            "output_path": str(tmp_path / "model.joblib"),
            "train_ratio": 0.7,
        },
        "model": {
            "type": "lightgbm",
            "params": {"n_estimators": 5, "min_child_samples": 2, "verbose": -1},
        },
        "evaluation": {"min_pr_auc": 0.5, "threshold": 0.5},
        "evaluation_gate": {
            "min_pr_auc_gain": 0.0,
            "max_latency_p95_ms": 10_000.0,
            "latency_samples": 3,
        },
        "mlflow": {
            "enabled": True,
            "tracking_uri": mlflow_tmp_uri,
            "experiment_name": "gate-tests",
            "registered_model_name": GATE_MODEL_NAME,
            "artifact_location": (tmp_path / "artifacts").as_uri(),
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path
