from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from mlflow import MlflowClient

from src.features.engineer import build_features
from src.models.tracking import (
    log_training_run,
    save_feature_importance_plot,
    save_pr_curve_plot,
)
from tests.conftest import make_inference_df

PNG_MAGIC = b"\x89PNG"
MODEL_NAME = "fraudguard-lgbm"
EXPERIMENT = "fraudguard-test"


@pytest.fixture
def tiny_model_data() -> tuple[LGBMClassifier, pd.DataFrame, pd.Series, np.ndarray]:
    """Fit a tiny LightGBM model on synthetic data with a separable V1 signal."""
    n_rows = 80
    df = make_inference_df(n_rows=n_rows)
    labels = np.zeros(n_rows, dtype=int)
    fraud_idx = [5, 15, 25, 35, 45, 55, 62, 68, 74, 78]
    labels[fraud_idx] = 1
    df.loc[fraud_idx, "V1"] = 6.0
    df.loc[df.index.difference(fraud_idx), "V1"] = -1.0
    X = build_features(df)
    y = pd.Series(labels)
    model = LGBMClassifier(
        n_estimators=10, max_depth=3, num_leaves=7, min_child_samples=2,
        random_state=42, verbose=-1,
    )
    model.fit(X, y)
    return model, X, y, model.predict_proba(X)[:, 1]


def _log(uri: str, tmp_path: Path, data: tuple, gate_passed: bool) -> dict[str, str | None]:
    model, X, y, y_prob = data
    return log_training_run(
        tracking_uri=uri,
        experiment_name=EXPERIMENT,
        registered_model_name=MODEL_NAME,
        run_name="unit-test",
        params={"n_estimators": 10, "learning_rate": 0.1},
        metrics={"pr_auc": 0.95, "roc_auc": 0.99},
        model=model,
        X_sample=X.head(5),
        y_val=y,
        y_prob=y_prob,
        threshold=0.5,
        gate_passed=gate_passed,
        artifact_location=(tmp_path / "artifacts").as_uri(),
    )


def test_save_plots_creates_valid_png_files_headless(tmp_path: Path, tiny_model_data) -> None:
    """Both plots are non-empty PNG files and no matplotlib figure stays open."""
    model, X, y, y_prob = tiny_model_data
    pr = save_pr_curve_plot(y, y_prob, tmp_path / "pr.png")
    fi = save_feature_importance_plot(model, list(X.columns), tmp_path / "fi.png")
    for path in (pr, fi):
        data = path.read_bytes()
        assert len(data) > 0
        assert data.startswith(PNG_MAGIC)
    assert plt.get_fignums() == []


def test_log_training_run_registers_and_aliases_staging_when_gate_passes(
    mlflow_tmp_uri: str, tmp_path: Path, tiny_model_data
) -> None:
    """A passing run logs everything, registers the model and points @staging at it."""
    result = _log(mlflow_tmp_uri, tmp_path, tiny_model_data, gate_passed=True)
    client = MlflowClient(tracking_uri=mlflow_tmp_uri)
    run = client.get_run(result["run_id"])
    assert run.data.params["n_estimators"] == "10"
    assert run.data.metrics["pr_auc"] == pytest.approx(0.95)
    assert run.data.tags["decision_threshold"] == "0.5"
    assert run.data.tags["gate_passed"] == "true"
    plots = {f.path for f in client.list_artifacts(result["run_id"], "plots")}
    assert plots == {"plots/pr_curve.png", "plots/feature_importance.png"}
    assert result["model_version"] == "1"
    staging = client.get_model_version_by_alias(MODEL_NAME, "staging")
    assert str(staging.version) == result["model_version"]


def test_log_training_run_logs_metrics_but_skips_registration_when_gate_fails(
    mlflow_tmp_uri: str, tmp_path: Path, tiny_model_data
) -> None:
    """A failed gate is still audited but never registered."""
    result = _log(mlflow_tmp_uri, tmp_path, tiny_model_data, gate_passed=False)
    client = MlflowClient(tracking_uri=mlflow_tmp_uri)
    run = client.get_run(result["run_id"])
    assert run.data.tags["gate_passed"] == "false"
    assert run.data.metrics["pr_auc"] == pytest.approx(0.95)
    plots = {f.path for f in client.list_artifacts(result["run_id"], "plots")}
    assert "plots/pr_curve.png" in plots
    assert result["model_version"] is None
    assert client.search_model_versions(f"name='{MODEL_NAME}'") == []


def test_save_feature_importance_plot_handles_top_n_larger_than_features(
    tmp_path: Path, tiny_model_data
) -> None:
    """top_n larger than the feature count plots every feature without error."""
    model, X, _, _ = tiny_model_data
    assert X.shape[1] == 33
    path = save_feature_importance_plot(model, list(X.columns), tmp_path / "fi.png", top_n=100)
    assert path.read_bytes().startswith(PNG_MAGIC)
    assert plt.get_fignums() == []
