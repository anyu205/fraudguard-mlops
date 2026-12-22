import hashlib
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from scripts.prepare_data import save_and_report
from src.data_versioning.dataset import (
    DataVersionMismatchError,
    fetch_data_version,
    merge_splits,
    resolve_data_md5,
)
from tests.conftest import make_inference_df


def write_split(path: Path, start: float, n_rows: int = 6) -> Path:
    """Write a valid labelled split whose Time runs start, start+10, start+20, ..."""
    df = make_inference_df(n_rows)
    df["Time"] = [start + 10.0 * i for i in range(n_rows)]
    df["Class"] = [i % 2 for i in range(n_rows)]
    df.to_parquet(path, index=False)
    return path


def write_pointer(data_path: Path, md5: str) -> None:
    """Write a minimal .dvc pointer next to ``data_path``."""
    data_path.with_name(data_path.name + ".dvc").write_text(
        f"outs:\n- md5: {md5}\n  hash: md5\n  path: {data_path.name}\n",
        encoding="utf-8",
    )


def test_merge_splits_keeps_chronological_order(tmp_path: Path) -> None:
    first = write_split(tmp_path / "v1.parquet", start=0.0)
    second = write_split(tmp_path / "v2.parquet", start=100.0)

    merged = merge_splits([first, second])

    assert len(merged) == 12
    assert merged["Time"].is_monotonic_increasing
    assert list(merged.index) == list(range(12))


def test_merge_splits_allows_equal_boundary_time(tmp_path: Path) -> None:
    first = write_split(tmp_path / "v1.parquet", start=0.0)  # ends at 50.0
    second = write_split(tmp_path / "v2.parquet", start=50.0)

    assert len(merge_splits([first, second])) == 12


def test_merge_splits_rejects_overlap(tmp_path: Path) -> None:
    first = write_split(tmp_path / "v1.parquet", start=0.0)
    second = write_split(tmp_path / "v2.parquet", start=100.0)

    with pytest.raises(ValueError, match="overlap"):
        merge_splits([second, first])
    with pytest.raises(ValueError, match="overlap"):
        merge_splits([first, first])


def test_resolve_data_md5_matches_pointer(tmp_path: Path) -> None:
    data_path = write_split(tmp_path / "data.parquet", start=0.0)
    expected = hashlib.md5(data_path.read_bytes()).hexdigest()

    assert resolve_data_md5(data_path) == expected

    write_pointer(data_path, expected)
    assert resolve_data_md5(data_path) == expected


def test_resolve_data_md5_detects_stale_file(tmp_path: Path) -> None:
    data_path = write_split(tmp_path / "data.parquet", start=0.0)
    write_pointer(data_path, "0" * 32)

    with pytest.raises(DataVersionMismatchError, match="dvc pull"):
        resolve_data_md5(data_path)


def test_save_and_report_writes_into_output_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    df = pd.read_parquet(write_split(tmp_path / "source.parquet", start=0.0))

    save_and_report({"a": df}, tmp_path / "out")

    assert (tmp_path / "out" / "a.parquet").exists()
    assert not (tmp_path / "a").exists()


def test_fetch_data_version_pulls_only_when_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing file is pulled with DVC; a matching one is left alone."""
    data_path = tmp_path / "data.parquet"
    md5 = hashlib.md5(b"right").hexdigest()
    write_pointer(data_path, md5)
    pulls: list[list[str]] = []

    def fake_pull(command: list[str], check: bool) -> None:
        pulls.append(command)
        data_path.write_bytes(b"right")

    monkeypatch.setattr(subprocess, "run", fake_pull)

    assert fetch_data_version(data_path) == md5
    assert fetch_data_version(data_path) == md5
    assert len(pulls) == 1
    assert pulls[0][-2:] == ["pull", f"{data_path}.dvc"]


def test_fetch_data_version_without_pointer_does_not_pull(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        fetch_data_version(tmp_path / "data.parquet")


def test_merge_splits_shifts_a_named_split_by_whole_days(tmp_path: Path) -> None:
    day = 86_400.0
    first = write_split(tmp_path / "v1.parquet", start=day + 1000.0)  # ends day + 1050
    drift = write_split(tmp_path / "drift.parquet", start=500.0)

    merged = merge_splits([first, drift], shift_by_days=[drift])

    moved = merged["Time"].iloc[6:].to_numpy()
    original = pd.read_parquet(drift)["Time"].to_numpy()
    # Day 1 would still overlap (day + 500), so the smallest shift is 2 days.
    assert list(moved - original) == [2 * day] * 6
    assert merged["Time"].is_monotonic_increasing


def test_merge_splits_never_shifts_unnamed_splits(tmp_path: Path) -> None:
    first = write_split(tmp_path / "v1.parquet", start=100.0)
    second = write_split(tmp_path / "v2.parquet", start=0.0)
    third = write_split(tmp_path / "v3.parquet", start=200.0)

    with pytest.raises(ValueError, match="overlap"):
        merge_splits([first, second, third], shift_by_days=[third])
    with pytest.raises(ValueError, match="Not among"):
        merge_splits([first], shift_by_days=[second])


def test_merge_splits_leaves_a_split_that_already_follows(tmp_path: Path) -> None:
    first = write_split(tmp_path / "v1.parquet", start=0.0)
    second = write_split(tmp_path / "v2.parquet", start=100.0)

    merged = merge_splits([first, second], shift_by_days=[second])

    assert merged["Time"].iloc[6] == 100.0
