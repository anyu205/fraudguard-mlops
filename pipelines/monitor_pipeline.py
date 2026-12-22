"""Prefect flow: recent predictions -> drift check -> retrain -> gate, with no manual step.

``python -m pipelines.monitor_pipeline`` checks once; ``--serve`` keeps checking on a schedule.
It needs the data, DVC and MinIO of a clone, so it runs on the host and not in a container.
"""

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml
from mlflow import MlflowClient
from prefect import flow, get_run_logger, task
from prefect.artifacts import create_markdown_artifact
from prefect.cache_policies import NO_CACHE
from sqlalchemy import create_engine, select

from pipelines.train_pipeline import PipelineResult, train_pipeline
from src.data_versioning.dataset import merge_splits, resolve_data_md5
from src.features.core import RAW_COLUMNS
from src.models.train import CONFIG_PATH, load_config, resolve_tracking_uri
from src.monitoring.drift import DriftReport, DriftSettings, detect_drift
from src.serving.database import PredictionLog

REPORTS_KEPT = 50


@dataclass(frozen=True)
class MonitorResult:
    """Outcome of one monitor run.

    Attributes:
        status: "not_enough_data", "no_drift", "already_tried" (drift, but this data
            version has already been used for a retraining), or what the retraining
            ended with: "promoted", "rejected" or "unchanged".
        rows: Predictions read from the log.
        drift: The drift check; None without enough data.
        report_path: The saved Evidently HTML report.
        data_md5: Data version of the retraining, if drift was found.
        pipeline: Result of the training pipeline, if it ran.
    """

    status: Literal[
        "not_enough_data",
        "no_drift",
        "already_tried",
        "promoted",
        "rejected",
        "unchanged",
    ]
    rows: int
    drift: DriftReport | None = None
    report_path: Path | None = None
    data_md5: str | None = None
    pipeline: PipelineResult | None = None


def database_url(cfg: dict[str, Any]) -> str:
    """The prediction log to read; the environment wins over the config."""
    return os.getenv("MONITOR_DATABASE_URL") or cfg["drift"]["database_url"]


def drift_settings(cfg: dict[str, Any]) -> DriftSettings:
    """Build the drift settings from the ``drift`` config section."""
    drift = cfg["drift"]
    return DriftSettings(
        key_features=tuple(drift["key_features"]),
        window=int(drift["window"]),
        share_threshold=float(drift["share_threshold"]),
        min_distance=float(drift["min_distance"]),
        null_quantile=float(drift["null_quantile"]),
    )


@task(cache_policy=NO_CACHE)
def read_window(url: str, window: int) -> pd.DataFrame:
    """Read the raw features of the latest ``window`` predictions, oldest first.

    The query is read-only (enforced by Postgres for Postgres URLs).
    """
    engine = create_engine(url)
    try:
        with engine.connect() as connection:
            if engine.dialect.name == "postgresql":
                connection = connection.execution_options(postgresql_readonly=True)
            query = (
                select(PredictionLog.input_features)
                .order_by(PredictionLog.id.desc())
                .limit(window)
            )
            rows = connection.execute(query).scalars().all()
    finally:
        engine.dispose()
    return pd.DataFrame(list(reversed(rows)), columns=list(RAW_COLUMNS))


def _summary(report: DriftReport) -> str:
    verdict = "yes" if report.drifted else "no"
    headline = (
        f"**Drift: {verdict}** - {report.share:.0%} of {len(report.features)} key features "
        f"drifted (limit {report.share_threshold:.0%}), window of {report.rows} rows."
    )
    lines = [
        headline,
        "",
        "| Feature | Distance | Threshold | Drifted |",
        "| :--- | ---: | ---: | :--- |",
    ]
    lines += [
        f"| {f.name} | {f.distance:.3f} | {f.threshold:.3f} | {'yes' if f.drifted else ''} |"
        for f in report.features
    ]
    return "\n".join(lines)


@task(cache_policy=NO_CACHE)
def check_drift(cfg: dict[str, Any], window: pd.DataFrame) -> tuple[DriftReport, Path]:
    """Compare the window with the reference and save the reports.

    Writes ``<time>.html`` (Evidently) and ``<time>.json`` (the verdict) to the report
    folder, keeps the newest ``REPORTS_KEPT`` of each and publishes a Prefect artifact.
    """
    reference = pd.read_parquet(cfg["drift"]["reference_path"])
    report, snapshot = detect_drift(reference, window, drift_settings(cfg))

    folder = Path(cfg["drift"]["report_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"drift-{datetime.now(UTC):%Y%m%dT%H%M%S%f}.html"
    snapshot.save_html(str(path))
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "share": report.share,
                "drifted": report.drifted,
                "rows": report.rows,
                "features": {
                    f.name: [f.distance, f.threshold, f.drifted] for f in report.features
                },
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    for suffix in ("html", "json"):
        for old in sorted(folder.glob(f"drift-*.{suffix}"))[:-REPORTS_KEPT]:
            old.unlink()

    create_markdown_artifact(
        _summary(report), key="drift-report", description=f"Evidently report: {path}"
    )
    return report, path


@task(cache_policy=NO_CACHE)
def build_candidate_data(cfg: dict[str, Any]) -> tuple[Path, str]:
    """Write base splits + new batch next to the dataset, without replacing it.

    Returns:
        The file and its MD5.
    """
    drift = cfg["drift"]
    new_batch = Path(drift["new_batch_path"])
    parts = [Path(part) for part in drift["base_parts"]] + [new_batch]
    merged = merge_splits(parts, shift_by_days=[new_batch])

    data_path = Path(cfg["data"]["input_path"])
    candidate = data_path.with_name("retrain_candidate.parquet")
    merged.to_parquet(candidate, index=False)
    with candidate.open("rb") as f:
        return candidate, hashlib.file_digest(f, "md5").hexdigest()


def already_tried(cfg: dict[str, Any], data_md5: str) -> bool:
    """Whether MLflow has a training run on this data with the retraining split.

    Any outcome counts, so a rejected model is not trained again and again.
    """
    client = MlflowClient(tracking_uri=resolve_tracking_uri(cfg["mlflow"]))
    experiment = client.get_experiment_by_name(cfg["mlflow"]["experiment_name"])
    if experiment is None:
        return False
    ratio = float(cfg["drift"]["retrain_train_ratio"])
    return bool(
        client.search_runs(
            [experiment.experiment_id],
            filter_string=(
                f"params.data_md5 = '{data_md5}' and params.train_ratio = '{ratio}'"
            ),
            max_results=1,
        )
    )


def run_dvc(command: str, path: Path) -> None:
    """Run one DVC command on ``path``; raises if it fails."""
    subprocess.run([sys.executable, "-m", "dvc", command, str(path)], check=True)


@task(cache_policy=NO_CACHE)
def publish_data(candidate: Path, data_path: Path) -> None:
    """Make the candidate the current data version: ``dvc add`` and ``dvc push``.

    Raises:
        DataVersionMismatchError: The current file has changes that are not versioned.
        subprocess.CalledProcessError: DVC failed.
    """
    if data_path.exists():
        resolve_data_md5(data_path)  # never overwrite data that DVC does not know
    candidate.replace(data_path)
    pointer = data_path.with_name(data_path.name + ".dvc")
    run_dvc("add", data_path)
    run_dvc("push", pointer)


def write_retrain_config(cfg: dict[str, Any]) -> Path:
    """Save the training config of the retraining: same model, other split."""
    retrain = copy.deepcopy(cfg)
    retrain["data"]["train_ratio"] = float(cfg["drift"]["retrain_train_ratio"])
    folder = Path(cfg["drift"]["report_dir"]).parent
    folder.mkdir(parents=True, exist_ok=True)
    # Not the file of `make train`, which local mode serves.
    retrain["data"]["output_path"] = str(folder / "retrain_lgbm.joblib")
    path = folder / "retrain_config.yaml"
    path.write_text(yaml.safe_dump(retrain, sort_keys=False), encoding="utf-8")
    return path


def _utf8_output() -> None:
    """MLflow prints emoji, which a cp1252 Windows console cannot encode."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


@flow(name="fraudguard-monitor")
def monitor_pipeline(config_path: Path = CONFIG_PATH) -> MonitorResult:
    """Check the latest predictions for drift and retrain if there is any.

    Args:
        config_path: Config with the ``drift`` section and the training settings.

    Returns:
        What the run found and did. A rejected retraining is a normal result.
    """
    _utf8_output()
    logger = get_run_logger()
    cfg = load_config(config_path)
    settings = drift_settings(cfg)

    window = read_window(database_url(cfg), settings.window)
    if len(window) < settings.window:
        logger.info(
            "Not enough data: %d predictions, %d needed", len(window), settings.window
        )
        return MonitorResult("not_enough_data", rows=len(window))

    report, report_path = check_drift(cfg, window)
    logger.info(
        "Drift share %.2f (limit %.2f): %s; report %s",
        report.share,
        report.share_threshold,
        ", ".join(report.drifted_features) or "no feature drifted",
        report_path,
    )
    if not report.drifted:
        return MonitorResult("no_drift", len(window), report, report_path)

    candidate, data_md5 = build_candidate_data(cfg)
    try:
        if already_tried(cfg, data_md5):
            logger.warning(
                "Drift, but data %s was already used for a retraining: nothing to do "
                "until there is new labelled data",
                data_md5,
            )
            return MonitorResult(
                "already_tried", len(window), report, report_path, data_md5
            )
        publish_data(candidate, Path(cfg["data"]["input_path"]))
    finally:
        candidate.unlink(missing_ok=True)

    result = train_pipeline(config_path=write_retrain_config(cfg))
    logger.info(
        "Retraining %s: version %s, @production is %s",
        result.status,
        result.model_version,
        result.production_version,
    )
    return MonitorResult(
        result.status, len(window), report, report_path, data_md5, result
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Monitor predictions for data drift.")
    parser.add_argument(
        "--config", type=Path, default=CONFIG_PATH, help="Config with a drift section."
    )
    parser.add_argument(
        "--serve", action="store_true", help="Keep running on a schedule."
    )
    parser.add_argument(
        "--interval", type=int, help="Seconds between runs (default: from the config)."
    )
    args = parser.parse_args(argv)
    _utf8_output()
    if not args.serve:
        monitor_pipeline(config_path=args.config)
        return 0
    interval = args.interval or int(load_config(args.config)["drift"]["interval_seconds"])
    # limit=1: a run that retrains takes longer than the interval; the next one waits.
    monitor_pipeline.serve(
        name="drift-monitor",
        interval=interval,
        limit=1,
        parameters={"config_path": str(args.config)},
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
