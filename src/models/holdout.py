"""The labelled holdout of the current data version (evaluation gate and ONNX parity)."""

from pathlib import Path
from typing import Any

import pandas as pd

from src.data_validation.schema import validate_training_data
from src.data_versioning.dataset import resolve_data_md5
from src.models.train import split_chronological


def load_holdout(cfg: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    """Return the validated holdout rows (raw columns plus ``Class``) and the data MD5.

    Args:
        cfg: The training config.

    Raises:
        DataVersionMismatchError: The data file does not match its .dvc pointer.
    """
    data_path = Path(cfg["data"]["input_path"])
    data_md5 = resolve_data_md5(data_path)
    df = validate_training_data(pd.read_parquet(data_path))
    _, holdout = split_chronological(df, float(cfg["data"]["train_ratio"]))
    return holdout, data_md5
