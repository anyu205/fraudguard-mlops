"""Build the versioned training dataset and identify the version on disk."""

import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

from src.data_validation.schema import validate_training_data


class DataVersionMismatchError(RuntimeError):
    """The data file on disk is not the version its .dvc pointer describes."""


def merge_splits(paths: list[Path]) -> pd.DataFrame:
    """Concatenate chronological splits into one training dataset.

    Args:
        paths: Parquet files, oldest first.

    Returns:
        Validated DataFrame in the given order, with index 0..n-1.

    Raises:
        ValueError: ``paths`` is empty, or a split starts before the previous one ends.
    """
    if not paths:
        raise ValueError("At least one split is required")

    parts: list[pd.DataFrame] = []
    previous_end: float | None = None
    for path in paths:
        part = validate_training_data(pd.read_parquet(path))
        start = float(part["Time"].min())
        # Equal is allowed: consecutive real splits share their boundary second.
        if previous_end is not None and start < previous_end:
            raise ValueError(
                f"{path} starts at Time={start}, which overlaps the previous split "
                f"(ends at {previous_end}); pass each split once, oldest first"
            )
        previous_end = float(part["Time"].max())
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def resolve_data_md5(data_path: Path) -> str:
    """Return the MD5 of the data file after checking it against its DVC pointer.

    Args:
        data_path: Data file; its pointer, if any, is ``<data_path>.dvc``.

    Returns:
        MD5 hex digest of the file's bytes (the same value DVC stores).

    Raises:
        DataVersionMismatchError: The pointer exists and describes other content.
    """
    with data_path.open("rb") as f:
        actual = hashlib.file_digest(f, "md5").hexdigest()

    pointer_path = data_path.with_name(data_path.name + ".dvc")
    if pointer_path.exists():
        pointer = yaml.safe_load(pointer_path.read_text(encoding="utf-8"))
        expected = pointer["outs"][0]["md5"]
        if actual != expected:
            raise DataVersionMismatchError(
                f"{data_path} has md5 {actual} but {pointer_path.name} expects "
                f"{expected}; run `uv run dvc pull` (or `dvc add` if you changed "
                "the data)"
            )
    return actual


def fetch_data_version(data_path: Path) -> str:
    """Return the data MD5, running ``dvc pull`` first if the file is missing or stale.

    ``dvc pull`` is run without ``--force``, so it refuses to overwrite local
    changes that are not in the DVC cache.

    Args:
        data_path: Data file; its pointer, if any, is ``<data_path>.dvc``.

    Returns:
        MD5 hex digest of the file's bytes.

    Raises:
        FileNotFoundError: The file is missing and has no pointer to pull from.
        subprocess.CalledProcessError: ``dvc pull`` failed.
        DataVersionMismatchError: The file still differs from its pointer.
    """
    pointer_path = data_path.with_name(data_path.name + ".dvc")
    try:
        return resolve_data_md5(data_path)
    except (FileNotFoundError, DataVersionMismatchError):
        if not pointer_path.exists():
            raise
    subprocess.run(
        [sys.executable, "-m", "dvc", "pull", str(pointer_path)], check=True
    )
    return resolve_data_md5(data_path)
