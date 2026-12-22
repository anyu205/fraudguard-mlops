from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from mlflow import MlflowClient

from scripts import evaluate_gate
from scripts.evaluate_gate import main, run_gate
from scripts.promote_model import promote
from src.models.evaluation_gate import ModelScore
from src.models.train import run_training
from tests.conftest import make_inference_df

MODEL_NAME = "gate-model"
FRAUD_ROWS = [5, 15, 25, 35, 45, 55, 62, 68, 74, 78]


@pytest.fixture
def gate_config(tmp_path: Path, mlflow_tmp_uri: str) -> Path:
    """Write a separable dataset and a config with a very loose latency limit."""
    df = make_inference_df(n_rows=80)
    df["Class"] = 0
    df.loc[FRAUD_ROWS, "Class"] = 1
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
            "registered_model_name": MODEL_NAME,
            "artifact_location": (tmp_path / "artifacts").as_uri(),
        },
    }
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


@pytest.fixture
def client(mlflow_tmp_uri: str) -> MlflowClient:
    return MlflowClient(tracking_uri=mlflow_tmp_uri)


def aliases(client: MlflowClient) -> dict[str, str]:
    """Return alias -> version with versions as strings."""
    found = client.get_registered_model(MODEL_NAME).aliases
    return {alias: str(version) for alias, version in found.items()}


def fake_scores(monkeypatch: pytest.MonkeyPatch, pr_auc: dict[str, float]) -> None:
    """Replace real scoring with fixed PR-AUC values per version."""

    def fake(
        version: str, model: Any, holdout: pd.DataFrame, samples: int
    ) -> ModelScore:
        return ModelScore(version, pr_auc[version], latency_p95_ms=10.0)

    monkeypatch.setattr(evaluate_gate, "score_model", fake)


def cli(gate_config: Path, uri: str, *extra: str) -> int:
    return main(["--config", str(gate_config), "--tracking-uri", uri, *extra])


def test_gate_promotes_better_candidate(
    gate_config: Path,
    client: MlflowClient,
    mlflow_tmp_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_training(gate_config)
    run_training(gate_config)
    promote(client, MODEL_NAME, 1)
    fake_scores(monkeypatch, {"1": 0.7157, "2": 0.7399})

    assert cli(gate_config, mlflow_tmp_uri) == 0

    assert aliases(client)["production"] == "2"
    assert aliases(client)["previous-production"] == "1"
    tags = client.get_model_version(MODEL_NAME, "2").tags
    assert tags["gate_decision"] == "promoted"
    assert tags["gate_production_pr_auc"] == "0.7157"


def test_gate_rejects_worse_candidate(
    gate_config: Path,
    client: MlflowClient,
    mlflow_tmp_uri: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_training(gate_config)
    run_training(gate_config)
    promote(client, MODEL_NAME, 1)
    before = aliases(client)
    fake_scores(monkeypatch, {"1": 0.7399, "2": 0.7188})

    assert cli(gate_config, mlflow_tmp_uri) == 3

    assert aliases(client) == before
    tags = client.get_model_version(MODEL_NAME, "2").tags
    assert tags["gate_decision"] == "rejected"


def test_gate_dry_run_changes_nothing(gate_config: Path, client: MlflowClient) -> None:
    """Real load and scoring; no production yet, so only latency decides."""
    run_training(gate_config)

    outcome = run_gate(client, gate_config, dry_run=True)

    assert outcome.status == "promoted"
    assert outcome.production is None
    assert outcome.candidate is not None
    assert 0.0 <= outcome.candidate.pr_auc <= 1.0
    assert aliases(client) == {"staging": "1"}
    assert "gate_decision" not in client.get_model_version(MODEL_NAME, "1").tags


def test_gate_candidate_already_production(
    gate_config: Path, client: MlflowClient, mlflow_tmp_uri: str
) -> None:
    run_training(gate_config)
    promote(client, MODEL_NAME, 1)

    assert run_gate(client, gate_config).status == "unchanged"
    assert cli(gate_config, mlflow_tmp_uri) == 0


def test_gate_production_without_lineage(
    gate_config: Path,
    client: MlflowClient,
    mlflow_tmp_uri: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run_training(gate_config)  # v1, the candidate (@staging)
    experiment = client.get_experiment_by_name("gate-tests")
    assert experiment is not None
    old_run = client.create_run(experiment.experiment_id, tags={"gate_passed": "true"})
    client.create_model_version(
        MODEL_NAME,
        source=f"{old_run.info.artifact_uri}/model",
        run_id=old_run.info.run_id,
    )
    promote(client, MODEL_NAME, 2)  # like a Week 3 model: no data_md5 param
    before = aliases(client)

    assert cli(gate_config, mlflow_tmp_uri) == 1

    assert "data-v1.0" in capsys.readouterr().err
    assert aliases(client) == before


def test_gate_without_staging_alias(
    gate_config: Path,
    client: MlflowClient,
    mlflow_tmp_uri: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    client.create_registered_model(MODEL_NAME)

    assert cli(gate_config, mlflow_tmp_uri) == 1
    assert "@staging" in capsys.readouterr().err
