"""The one feature definition, in NumPy only.

Serving calls :func:`build_feature_matrix` (its image has no pandas); training calls
``src.features.engineer.build_features``, a DataFrame wrapper over the same
:func:`derive_features`.
"""

import numpy as np

SECONDS_PER_DAY = 24 * 60 * 60
NIGHT_WINDOW_SECONDS = 5 * 60 * 60

# Column order of one raw transaction.
RAW_COLUMNS: tuple[str, ...] = ("Time", *(f"V{i}" for i in range(1, 29)), "Amount")

# Lock exact column order (and drop raw Time / target Class) to avoid train-serve skew.
FEATURE_COLUMNS: tuple[str, ...] = (
    *(f"V{i}" for i in range(1, 29)),
    "Amount",
    "amount_log",
    "hour_sin",
    "hour_cos",
    "is_night",
)


def derive_features(time: np.ndarray, amount: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the columns derived from raw ``Time`` (seconds) and ``Amount``.

    Args:
        time: Seconds since the first transaction.
        amount: Transaction amounts, >= 0.

    Returns:
        The derived columns, keyed by their names in ``FEATURE_COLUMNS``.
    """
    seconds_of_day = time % SECONDS_PER_DAY
    # Cyclical encoding keeps 23:59 adjacent to 00:00; both sin & cos are needed.
    angle = 2 * np.pi * (seconds_of_day / 3600.0) / 24.0
    return {
        # Compress heavy right-skewed Amount; log1p stays safe when Amount == 0.
        "amount_log": np.log1p(amount),
        "hour_sin": np.sin(angle),
        "hour_cos": np.cos(angle),
        # Explicit binary flag for late-night transactions (00:00 -> 05:00).
        "is_night": (seconds_of_day < NIGHT_WINDOW_SECONDS).astype(int),
    }


def build_feature_matrix(raw: np.ndarray) -> np.ndarray:
    """Turn raw transactions into model input.

    Args:
        raw: Shape (n, len(RAW_COLUMNS)), columns in ``RAW_COLUMNS`` order.

    Returns:
        A float64 array of shape (n, len(FEATURE_COLUMNS)) in that column order.
    """
    raw = np.asarray(raw, dtype=np.float64)
    columns = {name: raw[:, i] for i, name in enumerate(RAW_COLUMNS)}
    columns.update(derive_features(columns["Time"], columns["Amount"]))
    return np.column_stack([columns[name] for name in FEATURE_COLUMNS]).astype(np.float64)
