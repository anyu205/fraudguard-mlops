from typing import Any

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.features.core import FEATURE_COLUMNS
from src.models.evaluation_gate import (
    GateThresholds,
    LineageError,
    ModelScore,
    check_lineage,
    decide,
    measure_latency_p95_ms,
    score_model,
)
from tests.conftest import make_inference_df

LIMITS = GateThresholds(min_pr_auc_gain=0.0, max_latency_p95_ms=50.0, latency_samples=5)
LINEAGE = {"data_md5": "abc", "train_time_max": "100.0"}


class StubModel:
    """Scores a transaction by its Amount, so tests control the ranking."""

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        prob = X[:, FEATURE_COLUMNS.index("Amount")] / 1000.0
        return np.column_stack([1.0 - prob, prob])


def score(pr_auc: float, latency: float = 35.0, version: str = "1") -> ModelScore:
    return ModelScore(version=version, pr_auc=pr_auc, latency_p95_ms=latency)


def test_decide_promotes_better_and_fast_model() -> None:
    assert decide(score(0.7399), score(0.7157), LIMITS).passed


def test_decide_rejects_equal_pr_auc() -> None:
    assert not decide(score(0.74), score(0.74), LIMITS).passed


def test_decide_rejects_slow_model() -> None:
    decision = decide(score(0.80, latency=50.1), score(0.70), LIMITS)

    assert not decision.passed
    assert any("FAIL latency" in reason for reason in decision.reasons)
    assert decide(score(0.80, latency=50.0), score(0.70), LIMITS).passed


def test_decide_respects_min_gain() -> None:
    limits = GateThresholds(0.03, 50.0, 5)

    assert not decide(score(0.74), score(0.72), limits).passed
    assert decide(score(0.76), score(0.72), limits).passed


def test_decide_rejects_nan() -> None:
    assert not decide(score(float("nan")), score(0.70), LIMITS).passed


def test_decide_without_production() -> None:
    assert decide(score(0.71), None, LIMITS).passed
    assert not decide(score(0.71, latency=60.0), None, LIMITS).passed


def test_check_lineage_rejects_leak() -> None:
    check_lineage("production", LINEAGE, holdout_start=100.0)  # equal is allowed

    with pytest.raises(LineageError, match="inflated"):
        check_lineage("production", LINEAGE, holdout_start=99.0)


def test_check_lineage_rejects_other_dataset() -> None:
    check_lineage("candidate", LINEAGE, holdout_start=200.0, data_md5="abc")

    with pytest.raises(LineageError, match="dvc pull"):
        check_lineage("candidate", LINEAGE, holdout_start=200.0, data_md5="xyz")


def test_check_lineage_missing_params() -> None:
    with pytest.raises(LineageError, match="data-v1.0"):
        check_lineage("production", {}, holdout_start=200.0)


def test_measure_latency_uses_p95_after_warmup() -> None:
    durations = [9.0, 9.0, 0.010, 0.020, 0.030, 0.040]  # two slow warm-up calls
    ticks: list[float] = []
    now = 0.0
    for duration in durations:
        ticks += [now, now + duration]
        now += duration
    fake_clock = iter(ticks)

    result = measure_latency_p95_ms(
        StubModel(),
        make_inference_df(3),
        samples=4,
        warmup=2,
        clock=lambda: next(fake_clock),
    )

    assert result == pytest.approx(np.percentile([10.0, 20.0, 30.0, 40.0], 95))


def test_score_model_uses_unrounded_pr_auc() -> None:
    holdout: Any = make_inference_df(40)
    holdout["Class"] = [1 if i % 7 == 0 else 0 for i in range(40)]
    expected = average_precision_score(holdout["Class"], holdout["Amount"])

    result = score_model("7", StubModel(), holdout, samples=3)

    assert result.version == "7"
    assert result.pr_auc == pytest.approx(expected, abs=1e-12)
    assert result.latency_p95_ms > 0
