"""Compare recent transactions with the reference split, feature by feature, with Evidently.

Each key feature is scored with the normed Wasserstein distance: the distance between the two
distributions divided by the standard deviation of the reference. A window of consecutive
transactions covers minutes while the reference covers many hours, so it differs from the
reference even without any drift (above all in its time of day). A fixed threshold such as
Evidently's 0.1 would call almost every window drifted. The threshold of each feature is
therefore calibrated: it is the ``null_quantile`` of the distances of consecutive windows of
the reference itself, and never below ``min_distance``. Only the reference is used for this.
"""

import os
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pandas.core.dtypes.common as pandas_common
from scipy.stats import wasserstein_distance

from src.features.core import FEATURE_COLUMNS, RAW_COLUMNS, build_feature_matrix

# Evidently 0.7.23 imports a helper that pandas 3 removed. Only one of its legacy column type
# tests calls it, which this module does not use; without the name, `import evidently` fails.
if not hasattr(pandas_common, "infer_dtype_from_object"):

    def _removed_in_pandas_3(dtype: object) -> None:
        raise NotImplementedError("infer_dtype_from_object was removed in pandas 3")

    pandas_common.infer_dtype_from_object = _removed_in_pandas_3

from evidently import DataDefinition, Dataset, Report
from evidently.core.report import Snapshot
from evidently.metrics import ValueDrift


@dataclass(frozen=True)
class DriftSettings:
    """What counts as drift (the ``drift`` config section).

    Attributes:
        key_features: Names from ``FEATURE_COLUMNS`` that are checked.
        window: Number of rows one check compares with the reference.
        share_threshold: Drift if strictly more than this share of key features drifted.
        min_distance: Lowest per-feature threshold.
        null_quantile: Quantile of the reference windows' distances used as threshold.
    """

    key_features: tuple[str, ...]
    window: int = 1000
    share_threshold: float = 0.30
    min_distance: float = 0.1
    null_quantile: float = 0.95


@dataclass(frozen=True)
class FeatureDrift:
    """One key feature: its distance, its threshold and the verdict."""

    name: str
    distance: float
    threshold: float
    drifted: bool


@dataclass(frozen=True)
class DriftReport:
    """Result of one drift check.

    Attributes:
        features: One entry per key feature, in the configured order.
        share: Share of key features that drifted.
        share_threshold: The limit ``share`` was compared with.
        drifted: ``share`` is above ``share_threshold``.
        rows: Rows in the current window.
    """

    features: tuple[FeatureDrift, ...]
    share: float
    share_threshold: float
    drifted: bool
    rows: int

    @property
    def drifted_features(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.features if f.drifted)


def model_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Turn raw transactions into the model's features with the shared serving code."""
    matrix = build_feature_matrix(raw[list(RAW_COLUMNS)].to_numpy())
    return pd.DataFrame(matrix, columns=list(FEATURE_COLUMNS))


def _distance(reference: np.ndarray, current: np.ndarray) -> float:
    """Evidently's "wasserstein" statistic, without building a report for every window."""
    norm = max(float(np.std(reference)), 0.001)
    return float(wasserstein_distance(reference, current) / norm)


def calibrate_thresholds(
    reference: pd.DataFrame, settings: DriftSettings
) -> dict[str, float]:
    """Derive one threshold per key feature from consecutive windows of the reference.

    Args:
        reference: Model features of the reference split, in time order.
        settings: Window size, quantile and floor.

    Returns:
        Threshold per key feature.

    Raises:
        ValueError: The reference is shorter than one window.
    """
    starts = range(0, len(reference) - settings.window + 1, settings.window)
    if not starts:
        raise ValueError(
            f"The reference has {len(reference)} rows, fewer than the window of "
            f"{settings.window}"
        )

    def threshold(name: str) -> float:
        values = reference[name].to_numpy()
        null = [_distance(values, values[s : s + settings.window]) for s in starts]
        return max(
            settings.min_distance, float(np.quantile(null, settings.null_quantile))
        )

    # Sorting releases the GIL, so features are calibrated side by side.
    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1)) as pool:
        values = pool.map(threshold, settings.key_features)
        return dict(zip(settings.key_features, values, strict=True))


def detect_drift(
    reference: pd.DataFrame, current: pd.DataFrame, settings: DriftSettings
) -> tuple[DriftReport, Snapshot]:
    """Check the current transactions against the reference.

    Args:
        reference: Raw reference transactions, in time order.
        current: Raw recent transactions.
        settings: Key features and thresholds.

    Returns:
        The typed report and the Evidently result, which can be saved as HTML.

    Raises:
        ValueError: A key feature is unknown, or the reference is too short.
    """
    unknown = sorted(set(settings.key_features) - set(FEATURE_COLUMNS))
    if unknown or not settings.key_features:
        raise ValueError(f"key_features must name model features, got {unknown}")

    reference_features = model_features(reference)
    current_features = model_features(current)
    thresholds = calibrate_thresholds(reference_features, settings)

    names: Sequence[str] = settings.key_features
    definition = DataDefinition(numerical_columns=list(names))
    # Evidently flags distance >= threshold. A feature drifts only if it goes beyond what
    # the reference windows reach, so pass the next number above the threshold.
    snapshot = Report(
        [
            ValueDrift(
                column=name,
                method="wasserstein",
                threshold=float(np.nextafter(thresholds[name], np.inf)),
            )
            for name in names
        ]
    ).run(
        Dataset.from_pandas(current_features[list(names)], data_definition=definition),
        Dataset.from_pandas(reference_features[list(names)], data_definition=definition),
    )

    values = [float(metric["value"]) for metric in snapshot.dict()["metrics"]]
    features = tuple(
        FeatureDrift(name, value, thresholds[name], value > thresholds[name])
        for name, value in zip(names, values, strict=True)
    )
    share = sum(f.drifted for f in features) / len(features)
    report = DriftReport(
        features=features,
        share=share,
        share_threshold=settings.share_threshold,
        drifted=share > settings.share_threshold,
        rows=len(current),
    )
    return report, snapshot
