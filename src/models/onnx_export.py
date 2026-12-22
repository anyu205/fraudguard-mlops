"""Export a fitted LightGBM classifier to ONNX and prove it predicts the same.

ONNX tree ensembles compare in float32 while LightGBM compares in float64, so a value very
close to a split threshold can take the other branch. The parity check measures how often
that matters on real rows and refuses the export if it exceeds the tolerances below.
"""

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from lightgbm import LGBMClassifier
from mlflow import MlflowClient
from sklearn.metrics import average_precision_score

from src.features.core import FEATURE_COLUMNS
from src.serving.predictor import THRESHOLD_METADATA_KEY, OnnxModel
from src.serving.registry import ONNX_ARTIFACT

# Tolerances of the parity check.
MAX_P999_ABS_DIFF = 1e-4  # 99.9 % of rows must be this close
MAX_PR_AUC_DIFF = 1e-3
MAX_CHANGED_DECISION_RATE = 1e-4  # share of rows that may cross the threshold


class ParityError(RuntimeError):
    """The ONNX model does not predict like the LightGBM model."""


class MissingOnnxError(ValueError):
    """A registered version has no ONNX artifact."""


@dataclass(frozen=True)
class ParityReport:
    """How far the ONNX probabilities are from the LightGBM ones."""

    rows: int
    max_abs_diff: float
    p999_abs_diff: float
    pr_auc_diff: float | None  # None when the rows have only one class
    changed_decisions: int

    @property
    def passed(self) -> bool:
        """Whether every tolerance holds. NaN fails."""
        return (
            self.p999_abs_diff <= MAX_P999_ABS_DIFF
            and (self.pr_auc_diff is None or abs(self.pr_auc_diff) <= MAX_PR_AUC_DIFF)
            and self.changed_decisions <= MAX_CHANGED_DECISION_RATE * self.rows
        )

    def __str__(self) -> str:
        pr_auc = "n/a" if self.pr_auc_diff is None else f"{self.pr_auc_diff:+.2e}"
        return (
            f"parity on {self.rows} rows: max abs diff {self.max_abs_diff:.2e}, "
            f"p99.9 {self.p999_abs_diff:.2e}, PR-AUC diff {pr_auc}, "
            f"changed decisions {self.changed_decisions}"
        )


def convert_to_onnx(model: LGBMClassifier, threshold: float) -> bytes:
    """Convert a fitted binary classifier.

    Args:
        model: Classifier fitted on ``FEATURE_COLUMNS``.
        threshold: Decision threshold, stored in the file's metadata.

    Returns:
        An ONNX model with one float input (n, len(FEATURE_COLUMNS)) and one output,
        ``probabilities`` (n, 2), without ZipMap.
    """
    # Imported here: only exporting needs the converter.
    from onnxmltools import convert_lightgbm
    from onnxmltools.convert.common.data_types import FloatTensorType

    onnx_model = convert_lightgbm(
        model,
        initial_types=[("features", FloatTensorType([None, len(FEATURE_COLUMNS)]))],
        zipmap=False,
    )
    # Keep only the probabilities (the converter declares a wrong shape for "label").
    outputs = [o for o in onnx_model.graph.output if o.name == "probabilities"]
    del onnx_model.graph.output[:]
    onnx_model.graph.output.extend(outputs)
    entry = onnx_model.metadata_props.add()
    entry.key, entry.value = THRESHOLD_METADATA_KEY, str(threshold)
    return onnx_model.SerializeToString()


def check_parity(
    model: LGBMClassifier,
    model_bytes: bytes,
    features: object,
    labels: object,
    threshold: float,
) -> ParityReport:
    """Compare both models on the same rows.

    Args:
        model: The LightGBM classifier.
        model_bytes: Its ONNX export.
        features: Feature rows as ``build_features`` returns them.
        labels: Binary labels of those rows.
        threshold: Decision threshold.

    Returns:
        The measured differences.
    """
    expected = model.predict_proba(features)[:, 1]
    actual = OnnxModel(model_bytes).predict_proba(features)[:, 1]
    diff = np.abs(expected - actual)
    both_classes = len(np.unique(np.asarray(labels))) == 2
    return ParityReport(
        rows=len(diff),
        max_abs_diff=float(diff.max()),
        p999_abs_diff=float(np.percentile(diff, 99.9)),
        pr_auc_diff=float(
            average_precision_score(labels, actual)
            - average_precision_score(labels, expected)
        )
        if both_classes
        else None,
        changed_decisions=int(((expected >= threshold) != (actual >= threshold)).sum()),
    )


def export_with_parity(
    model: LGBMClassifier, features: object, labels: object, threshold: float
) -> tuple[bytes, ParityReport]:
    """Convert and check in one step.

    Raises:
        ParityError: The ONNX model is outside the tolerances.
    """
    model_bytes = convert_to_onnx(model, threshold)
    report = check_parity(model, model_bytes, features, labels, threshold)
    if not report.passed:
        raise ParityError(f"ONNX export refused; {report}")
    return model_bytes, report


def has_onnx(client: MlflowClient, run_id: str | None) -> bool:
    """Return whether the run has the ONNX artifact."""
    if not run_id:
        return False
    folder = ONNX_ARTIFACT.rsplit("/", 1)[0]
    return any(item.path == ONNX_ARTIFACT for item in client.list_artifacts(run_id, folder))


def load_onnx_version(client: MlflowClient, model_name: str, version: str) -> OnnxModel:
    """Load the ONNX model of a registered version, which is what serving runs.

    Raises:
        MissingOnnxError: The version has no ONNX artifact.
    """
    run_id = client.get_model_version(model_name, version).run_id
    if not has_onnx(client, run_id):
        raise MissingOnnxError(
            f"Version {version} of '{model_name}' has no ONNX artifact "
            f"({ONNX_ARTIFACT}); add it with `make onnx v={version}` or "
            f"`uv run python scripts/export_onnx.py --version {version}`"
        )
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = client.download_artifacts(run_id, ONNX_ARTIFACT, tmp_dir)
        return OnnxModel(Path(path).read_bytes())


def attach_onnx(
    client: MlflowClient,
    model_name: str,
    version: str,
    features: object,
    labels: object,
) -> ParityReport:
    """Export a registered version and add the ONNX file to its run.

    Only that file is added: params, metrics, tags and aliases stay as they are.

    Args:
        client: MLflow client bound to the tracking server.
        model_name: Registered model name.
        version: Version to export.
        features: Rows for the parity check, as ``build_features`` returns them.
        labels: Binary labels of those rows.

    Returns:
        The parity report.

    Raises:
        ParityError: The export is outside the tolerances; nothing is uploaded.
    """
    import mlflow
    import mlflow.lightgbm

    run_id = client.get_model_version(model_name, version).run_id
    threshold = float(client.get_run(run_id).data.tags.get(THRESHOLD_METADATA_KEY, 0.5))
    # load_model resolves models:/ through the global URI, not through `client`.
    mlflow.set_tracking_uri(client.tracking_uri)
    model = mlflow.lightgbm.load_model(f"models:/{model_name}/{version}")
    model_bytes, report = export_with_parity(model, features, labels, threshold)
    folder, filename = ONNX_ARTIFACT.rsplit("/", 1)
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / filename
        path.write_bytes(model_bytes)
        client.log_artifact(run_id, str(path), artifact_path=folder)
    return report
