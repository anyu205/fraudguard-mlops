from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from mlflow import MlflowClient
from prefect import flow
from prefect.testing.utilities import prefect_test_harness

from pipelines import train_pipeline as pipeline
from scripts import evaluate_gate
from src.models.evaluation_gate import ModelScore
from tests.conftest import GATE_MODEL_NAME as MODEL_NAME


@pytest.fixture(scope="module", autouse=True)
def prefect_backend() -> Iterator[None]:
    """Run flows against a temporary Prefect server, never a real one."""
    with prefect_test_harness(server_startup_timeout=120):
        yield


def aliases(uri: str) -> dict[str, str]:
    """Return alias -> version with versions as strings."""
    found = MlflowClient(tracking_uri=uri).get_registered_model(MODEL_NAME).aliases
    return {alias: str(version) for alias, version in found.items()}


def test_pipeline_promotes_then_rejects_a_tie_when_called_from_a_flow(
    gate_config: Path, mlflow_tmp_uri: str
) -> None:
    @flow
    def parent() -> list[pipeline.PipelineResult]:
        return [pipeline.train_pipeline(config_path=gate_config) for _ in range(2)]

    first, second = parent()

    assert (first.status, first.model_version) == ("promoted", "1")
    assert first.production_version == "1"
    # The same data and config give the same model: not strictly better.
    assert (second.status, second.model_version) == ("rejected", "2")
    assert second.production_version == "1"
    assert aliases(mlflow_tmp_uri) == {"production": "1", "staging": "2"}


def test_pipeline_gates_its_own_version_not_staging(
    gate_config: Path, mlflow_tmp_uri: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline.train_pipeline(config_path=gate_config)
    real_train = pipeline.train_and_log

    def train_then_lose_staging(*args: Any, **kwargs: Any) -> Any:
        result = real_train(*args, **kwargs)
        client = MlflowClient(tracking_uri=mlflow_tmp_uri)
        client.set_registered_model_alias(MODEL_NAME, "staging", "1")
        return result

    def fake_score(
        version: str, model: Any, holdout: pd.DataFrame, samples: int
    ) -> ModelScore:
        return ModelScore(version, {"1": 0.7, "2": 0.8}[version], 10.0)

    monkeypatch.setattr(pipeline, "train_and_log", train_then_lose_staging)
    monkeypatch.setattr(evaluate_gate, "score_model", fake_score)

    result = pipeline.train_pipeline(config_path=gate_config)

    assert (result.status, result.model_version) == ("promoted", "2")
    assert aliases(mlflow_tmp_uri)["production"] == "2"


def test_pipeline_dry_run_does_not_promote(
    gate_config: Path, mlflow_tmp_uri: str
) -> None:
    result = pipeline.train_pipeline(config_path=gate_config, dry_run=True)

    assert result.status == "promoted"
    assert result.production_version is None
    assert aliases(mlflow_tmp_uri) == {"staging": "1"}


def test_pipeline_rejects_model_below_floor(
    gate_config: Path, mlflow_tmp_uri: str
) -> None:
    cfg = yaml.safe_load(gate_config.read_text(encoding="utf-8"))
    cfg["evaluation"]["min_pr_auc"] = 1.01
    gate_config.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    result = pipeline.train_pipeline(config_path=gate_config)

    assert result.status == "rejected"
    assert result.model_version is None
    assert result.production_version is None
    assert MlflowClient(tracking_uri=mlflow_tmp_uri).search_model_versions() == []


def test_pipeline_fails_on_real_errors(gate_config: Path) -> None:
    cfg = yaml.safe_load(gate_config.read_text(encoding="utf-8"))
    Path(cfg["data"]["input_path"]).unlink()

    with pytest.raises(FileNotFoundError):
        pipeline.train_pipeline(config_path=gate_config)
