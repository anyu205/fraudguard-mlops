from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from mlflow import MlflowClient

from scripts import export_onnx
from scripts.evaluate_gate import run_gate
from scripts.promote_model import main as promote_main
from src.features.core import FEATURE_COLUMNS
from src.features.engineer import build_features
from src.models import onnx_export
from src.models.onnx_export import (
    MissingOnnxError,
    ParityError,
    ParityReport,
    export_with_parity,
    has_onnx,
)
from src.models.train import run_training, train_and_log
from src.serving.predictor import OnnxModel
from tests.conftest import GATE_MODEL_NAME as MODEL_NAME
from tests.conftest import make_inference_df


@pytest.fixture
def fitted() -> tuple[LGBMClassifier, pd.DataFrame, pd.Series]:
    features = build_features(make_inference_df(400))
    labels = pd.Series((features["V1"] + features["V2"] > 1.0).astype(int))
    model = LGBMClassifier(n_estimators=30, verbose=-1, random_state=42)
    return model.fit(features, labels), features, labels


def test_onnx_model_matches_lightgbm(
    fitted: tuple[LGBMClassifier, pd.DataFrame, pd.Series],
) -> None:
    model, features, labels = fitted

    model_bytes, report = export_with_parity(model, features, labels, threshold=0.3)
    loaded = OnnxModel(model_bytes)
    probabilities = loaded.predict_proba(features)

    assert report.passed and report.rows == 400
    assert probabilities.shape == (400, 2)  # a tensor, not a list of dicts (ZipMap)
    np.testing.assert_allclose(probabilities, model.predict_proba(features), atol=1e-4)
    assert loaded.metadata["decision_threshold"] == "0.3"
    assert loaded.predict_proba(features.iloc[:1]).shape == (1, 2)
    assert len(FEATURE_COLUMNS) == loaded._session.get_inputs()[0].shape[1]


def test_export_fails_loudly_without_parity(
    fitted: tuple[LGBMClassifier, pd.DataFrame, pd.Series],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, features, labels = fitted
    other = LGBMClassifier(n_estimators=1, verbose=-1).fit(features, 1 - labels)
    real_convert = onnx_export.convert_to_onnx
    monkeypatch.setattr(
        onnx_export, "convert_to_onnx", lambda _, threshold: real_convert(other, threshold)
    )

    with pytest.raises(ParityError, match="max abs diff"):
        export_with_parity(model, features, labels, threshold=0.5)


@pytest.mark.parametrize(
    ("report", "passed"),
    [
        (ParityReport(100_000, 0.5, 1e-7, 0.0, 10), True),
        (ParityReport(100_000, 0.5, 1e-7, 0.0, 11), False),  # too many decisions moved
        (ParityReport(100_000, 0.5, 2e-4, 0.0, 0), False),
        (ParityReport(100_000, 0.5, 1e-7, 2e-3, 0), False),
        (ParityReport(100_000, 0.5, float("nan"), 0.0, 0), False),
    ],
)
def test_parity_tolerances(report: ParityReport, passed: bool) -> None:
    assert report.passed is passed


def test_training_attaches_the_onnx_file(gate_config: Path, mlflow_tmp_uri: str) -> None:
    run_training(gate_config)

    client = MlflowClient(tracking_uri=mlflow_tmp_uri)
    assert has_onnx(client, client.get_model_version(MODEL_NAME, "1").run_id)


def test_gate_names_the_fix_and_backfill_only_adds_the_file(
    gate_config: Path, mlflow_tmp_uri: str, capsys: pytest.CaptureFixture[str]
) -> None:
    train_and_log(gate_config)  # registers without the ONNX file, like a Week 5 version
    client = MlflowClient(tracking_uri=mlflow_tmp_uri)
    run_id = client.get_model_version(MODEL_NAME, "1").run_id

    with pytest.raises(MissingOnnxError, match="make onnx v=1"):
        run_gate(client, gate_config)
    assert promote_main(
        ["--model-name", MODEL_NAME, "--version", "1", "--tracking-uri", mlflow_tmp_uri]
    ) == 0
    assert "no ONNX artifact" in capsys.readouterr().err

    def snapshot() -> tuple:
        run = client.get_run(run_id)
        version = client.get_model_version(MODEL_NAME, "1")
        aliases = client.get_registered_model(MODEL_NAME).aliases
        return run.data.params, run.data.metrics, run.data.tags, version.tags, aliases

    before = snapshot()
    args = ["--config", str(gate_config), "--tracking-uri", mlflow_tmp_uri, "--version", "1"]

    assert export_onnx.main(args) == 0
    assert has_onnx(client, run_id)
    assert snapshot() == before
    assert export_onnx.main(args) == 0  # a second run leaves the file alone
    assert "already has" in capsys.readouterr().out


def test_backfill_reports_a_missing_version(
    gate_config: Path, mlflow_tmp_uri: str, capsys: pytest.CaptureFixture[str]
) -> None:
    run_training(gate_config)

    code = export_onnx.main(
        ["--config", str(gate_config), "--tracking-uri", mlflow_tmp_uri, "--version", "9"]
    )

    assert code == 1
    assert "v9: ERROR" in capsys.readouterr().err
