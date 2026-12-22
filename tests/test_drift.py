from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pipelines.monitor_pipeline import drift_settings
from src.features.core import FEATURE_COLUMNS
from src.models.train import load_config
from src.monitoring.drift import (
    DriftSettings,
    calibrate_thresholds,
    detect_drift,
    model_features,
)
from tests.conftest import make_inference_df

# A floor well above sampling noise (about 0.1 for 200 rows) and well below the shift of 3.
SETTINGS = DriftSettings(
    key_features=("V1", "V2", "V3", "Amount"), window=200, min_distance=0.3
)


def make_reference(n_rows: int = 2000) -> pd.DataFrame:
    """Stationary transactions over half a day."""
    df = make_inference_df(n_rows)
    df["Time"] = np.linspace(0.0, 43_200.0, n_rows)
    return df


def shifted(df: pd.DataFrame, columns: list[str], by: float) -> pd.DataFrame:
    out = df.copy()
    out[columns] = out[columns] + by
    return out


def test_a_window_like_the_reference_is_not_drift() -> None:
    reference = make_reference()
    window = reference.iloc[::10]

    report, _ = detect_drift(reference, window, SETTINGS)

    assert (report.drifted, report.share, report.rows) == (False, 0.0, 200)
    assert report.drifted_features == ()


def test_shifted_features_are_drift() -> None:
    reference = make_reference()
    window = shifted(reference.iloc[::10], ["V1", "V2"], by=3.0)

    report, snapshot = detect_drift(reference, window, SETTINGS)

    assert report.drifted
    assert report.drifted_features == ("V1", "V2")
    assert report.share == 0.5
    assert len(snapshot.dict()["metrics"]) == 4


def test_the_share_limit_is_strict() -> None:
    reference = make_reference()
    window = shifted(reference.iloc[::10], ["V1"], by=3.0)

    at_the_limit, _ = detect_drift(
        reference, window, replace(SETTINGS, share_threshold=0.25)
    )
    above, _ = detect_drift(reference, window, replace(SETTINGS, share_threshold=0.2))

    assert (at_the_limit.share, at_the_limit.drifted) == (0.25, False)
    assert above.drifted


def test_thresholds_follow_the_variation_between_reference_windows() -> None:
    """A feature that trends over time gets a high threshold, so a window is not drift."""
    reference = make_reference()
    reference["V1"] = np.linspace(-5.0, 5.0, len(reference))

    thresholds = calibrate_thresholds(model_features(reference), SETTINGS)
    report, _ = detect_drift(reference, reference.iloc[:200], SETTINGS)

    assert thresholds["V1"] > 1.0
    assert thresholds["V2"] < 0.5
    assert "V1" not in report.drifted_features


def test_evidently_computes_the_distance_used_for_calibration() -> None:
    """With the current window equal to a reference window, both give the same number."""
    reference = make_reference(400)
    settings = replace(SETTINGS, window=200, null_quantile=1.0, min_distance=0.0)

    thresholds = calibrate_thresholds(model_features(reference), settings)
    first, _ = detect_drift(reference, reference.iloc[:200], settings)
    second, _ = detect_drift(reference, reference.iloc[200:], settings)

    for a, b in zip(first.features, second.features, strict=True):
        assert max(a.distance, b.distance) == pytest.approx(thresholds[a.name])
        assert not a.drifted and not b.drifted


def test_drift_rejects_unknown_features_and_a_short_reference() -> None:
    reference = make_reference(100)

    with pytest.raises(ValueError, match="key_features"):
        detect_drift(reference, reference, replace(SETTINGS, key_features=("nope",)))
    with pytest.raises(ValueError, match="fewer than the window"):
        detect_drift(reference, reference, SETTINGS)


def test_the_repository_config_names_real_features() -> None:
    cfg = load_config()
    settings = drift_settings(cfg)

    assert set(settings.key_features) <= set(FEATURE_COLUMNS)
    assert len(set(settings.key_features)) == len(settings.key_features)
    assert (settings.share_threshold, settings.window) == (0.30, 1000)
