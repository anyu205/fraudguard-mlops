"""Decide whether a candidate model may replace the production model.

Everything here is pure: no MLflow calls, no file access, no printing.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.features.core import RAW_COLUMNS, build_feature_matrix


class LineageError(RuntimeError):
    """A model cannot be scored fairly on the current holdout."""


@dataclass(frozen=True)
class GateThresholds:
    """Limits read from the ``evaluation_gate`` config section."""

    min_pr_auc_gain: float
    max_latency_p95_ms: float
    latency_samples: int


@dataclass(frozen=True)
class ModelScore:
    """Measurements of one model version on the shared holdout."""

    version: str
    pr_auc: float
    latency_p95_ms: float


@dataclass(frozen=True)
class GateDecision:
    """Outcome of the gate plus one human-readable line per check."""

    passed: bool
    reasons: tuple[str, ...]


def check_lineage(
    role: str,
    params: dict[str, str],
    holdout_start: float,
    data_md5: str | None = None,
) -> None:
    """Ensure a model never saw the holdout during training.

    Args:
        role: "candidate" or "production", used in error messages.
        params: MLflow params of the run that trained the model (all strings).
        holdout_start: Earliest ``Time`` in the holdout.
        data_md5: If given, the model must have been trained on this data version.

    Raises:
        LineageError: Lineage is missing, the data version differs, or the
            training window reaches into the holdout.
    """
    if "data_md5" not in params or "train_time_max" not in params:
        raise LineageError(
            f"The {role} model has no data lineage (trained before Week 4); check out "
            "data-v1.0, retrain it and promote that version first"
        )
    if data_md5 is not None and params["data_md5"] != data_md5:
        raise LineageError(
            f"The {role} model was trained on data {params['data_md5']} but the current "
            f"dataset is {data_md5}; check out its .dvc pointer and run `uv run dvc pull`"
        )
    train_time_max = float(params["train_time_max"])
    if train_time_max > holdout_start:
        raise LineageError(
            f"The {role} model was trained up to Time={train_time_max}, past the holdout "
            f"start {holdout_start}; its score would be inflated"
        )


def measure_latency_p95_ms(
    model: Any,
    raw_rows: pd.DataFrame,
    samples: int,
    warmup: int = 20,
    clock: Callable[[], float] = time.perf_counter,
) -> float:
    """Measure p95 latency of feature building plus prediction, one row per call.

    This is the work one /predict request does between validation and the database.

    Args:
        model: Object exposing ``predict_proba`` on a feature matrix.
        raw_rows: Raw transactions (no ``Class``); reused in a cycle if too few.
        samples: Number of timed calls.
        warmup: Number of untimed calls made first.
        clock: Monotonic clock in seconds (replaced in tests).

    Returns:
        95th percentile latency in milliseconds.
    """
    raw = raw_rows[list(RAW_COLUMNS)].to_numpy(dtype=np.float64)
    durations_ms: list[float] = []
    for i in range(warmup + samples):
        index = i % len(raw)
        row = raw[index : index + 1]
        start = clock()
        model.predict_proba(build_feature_matrix(row))
        elapsed_ms = (clock() - start) * 1000.0
        if i >= warmup:
            durations_ms.append(elapsed_ms)
    return float(np.percentile(durations_ms, 95))


def score_model(
    version: str, model: Any, holdout: pd.DataFrame, samples: int
) -> ModelScore:
    """Score one model on the labelled holdout.

    Args:
        version: Registry version, kept for reporting.
        model: Object exposing ``predict_proba`` on a feature matrix.
        holdout: Raw transactions including ``Class``.
        samples: Number of timed calls for the latency measurement.

    Returns:
        Unrounded PR-AUC and p95 latency.
    """
    features = build_feature_matrix(holdout[list(RAW_COLUMNS)].to_numpy())
    y_prob = model.predict_proba(features)[:, 1]
    return ModelScore(
        version=version,
        pr_auc=float(average_precision_score(holdout["Class"], y_prob)),
        latency_p95_ms=measure_latency_p95_ms(
            model, holdout.drop(columns="Class"), samples
        ),
    )


def decide(
    candidate: ModelScore,
    production: ModelScore | None,
    thresholds: GateThresholds,
) -> GateDecision:
    """Apply the gate rules: better PR-AUC and latency within the limit.

    Args:
        candidate: Score of the new model.
        production: Score of the current model, or None for the first promotion.
        thresholds: Gate limits.

    Returns:
        The decision; every check contributes one line to ``reasons``.
    """
    # Both checks say "passes only if": any comparison with NaN is False, so NaN fails.
    latency_ok = candidate.latency_p95_ms <= thresholds.max_latency_p95_ms
    latency_line = (
        f"{'PASS' if latency_ok else 'FAIL'} latency p95 "
        f"{candidate.latency_p95_ms:.1f} ms "
        f"(limit {thresholds.max_latency_p95_ms:.1f} ms)"
    )
    reasons = [latency_line]
    if production is None:
        reasons.append("SKIP PR-AUC comparison: no production model yet")
        return GateDecision(passed=latency_ok, reasons=tuple(reasons))

    pr_auc_ok = candidate.pr_auc > production.pr_auc + thresholds.min_pr_auc_gain
    reasons.append(
        f"{'PASS' if pr_auc_ok else 'FAIL'} PR-AUC {candidate.pr_auc:.4f} vs production "
        f"{production.pr_auc:.4f} (required gain > {thresholds.min_pr_auc_gain:.4f})"
    )
    return GateDecision(passed=latency_ok and pr_auc_ok, reasons=tuple(reasons))
