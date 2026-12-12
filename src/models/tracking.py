"""Headless plotting and MLflow experiment tracking for FraudGuard training runs."""

import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # must run before pyplot is imported

import matplotlib.pyplot as plt
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.metrics import average_precision_score, precision_recall_curve


def save_pr_curve_plot(y_true: pd.Series, y_prob: np.ndarray, output_path: Path) -> Path:
    """Save a precision-recall curve as a PNG file.

    Args:
        y_true: Ground-truth binary labels.
        y_prob: Predicted fraud probabilities.
        output_path: Destination PNG path (parent folders are created).

    Returns:
        The path of the written PNG.
    """
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    try:
        ax.step(recall, precision, where="post", label=f"PR-AUC = {pr_auc:.4f}")
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title("Precision-Recall Curve")
        ax.legend(loc="lower left")
        fig.tight_layout()
        fig.savefig(output_path, dpi=120)
    finally:
        plt.close(fig)
    return output_path


def save_feature_importance_plot(
    model: LGBMClassifier,
    feature_names: list[str],
    output_path: Path,
    top_n: int = 15,
) -> Path:
    """Save a horizontal bar chart of the top-N feature importances as a PNG file.

    Args:
        model: Fitted LGBMClassifier exposing ``feature_importances_``.
        feature_names: Column names, in the same order as the training features.
        output_path: Destination PNG path (parent folders are created).
        top_n: Maximum number of features to draw.

    Returns:
        The path of the written PNG.
    """
    ranked = sorted(
        zip(feature_names, model.feature_importances_, strict=True),
        key=lambda pair: pair[1],
        reverse=True,
    )[:top_n]
    names = [name for name, _ in ranked]
    values = [float(value) for _, value in ranked]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 0.35 * len(names) + 1.5))
    try:
        ax.barh(names, values)
        ax.invert_yaxis()
        ax.set_xlabel("Importance (split count)")
        ax.set_title(f"Top {len(names)} Feature Importances")
        fig.tight_layout()
        fig.savefig(output_path, dpi=120)
    finally:
        plt.close(fig)
    return output_path


def log_training_run(
    tracking_uri: str,
    experiment_name: str,
    registered_model_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    model: LGBMClassifier,
    X_sample: pd.DataFrame,
    y_val: pd.Series,
    y_prob: np.ndarray,
    threshold: float,
    gate_passed: bool,
    artifact_location: str | None = None,
) -> dict[str, str | None]:
    """Log one training run to MLflow and register the model when the gate passed.

    Args:
        tracking_uri: MLflow tracking URI (HTTP server or sqlite:/// URI).
        experiment_name: Experiment to log into; created if missing.
        registered_model_name: Model Registry name for the new version.
        run_name: Human-readable run name.
        params: Hyperparameters to log.
        metrics: Validation metrics to log.
        model: Fitted classifier.
        X_sample: A few feature rows used to infer the model signature.
        y_val: Validation labels used for the PR curve.
        y_prob: Validation fraud probabilities used for the PR curve.
        threshold: Decision threshold stored as a run tag.
        gate_passed: Whether the evaluation gate passed.
        artifact_location: Artifact root used only if the experiment does not exist yet.

    Returns:
        ``{"run_id": ..., "model_version": ...}``; model_version is None when the gate failed.
    """
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    if client.get_experiment_by_name(experiment_name) is None:
        client.create_experiment(experiment_name, artifact_location=artifact_location)
    mlflow.set_experiment(experiment_name)

    model_version: str | None = None
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.set_tags(
            {
                "decision_threshold": str(threshold),
                "gate_passed": str(gate_passed).lower(),
            }
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            pr_path = save_pr_curve_plot(y_val, y_prob, Path(tmp_dir) / "pr_curve.png")
            fi_path = save_feature_importance_plot(
                model, list(X_sample.columns), Path(tmp_dir) / "feature_importance.png"
            )
            mlflow.log_artifact(str(pr_path), artifact_path="plots")
            mlflow.log_artifact(str(fi_path), artifact_path="plots")

        if gate_passed:
            signature = infer_signature(X_sample, model.predict_proba(X_sample))
            info = mlflow.lightgbm.log_model(
                model,
                name="model",
                signature=signature,
                input_example=X_sample,
                registered_model_name=registered_model_name,
            )
            model_version = str(info.registered_model_version)
            client.set_registered_model_alias(registered_model_name, "staging", model_version)

    return {"run_id": run.info.run_id, "model_version": model_version}
