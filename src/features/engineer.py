"""Pandas wrapper of the shared feature definition, used by training and evaluation."""

import pandas as pd

from src.features.core import (
    FEATURE_COLUMNS,
    NIGHT_WINDOW_SECONDS,
    RAW_COLUMNS,
    SECONDS_PER_DAY,
    derive_features,
)

__all__ = [
    "FEATURE_COLUMNS",
    "NIGHT_WINDOW_SECONDS",
    "RAW_COLUMNS",
    "SECONDS_PER_DAY",
    "build_features",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build stateless fraud-detection features and return columns in FEATURE_COLUMNS order."""
    # Copy without resetting index so caller slices keep alignment with y labels.
    df_cpy = df.copy()
    derived = derive_features(df_cpy["Time"].to_numpy(), df_cpy["Amount"].to_numpy())
    for name, values in derived.items():
        df_cpy[name] = values

    # Selecting FEATURE_COLUMNS drops raw monotonic Time and optional Class in one step.
    return df_cpy[list(FEATURE_COLUMNS)]
