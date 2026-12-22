"""Prefect flow: data version -> validation -> train/register -> ONNX export -> gate."""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd
from mlflow import MlflowClient
from prefect import flow, get_run_logger, task
from prefect.cache_policies import NO_CACHE

from scripts.evaluate_gate import GateOutcome, run_gate
from scripts.promote_model import PRODUCTION_ALIAS
from src.data_validation.schema import validate_training_data
from src.data_versioning.dataset import fetch_data_version
from src.models.train import (
    CONFIG_PATH,
    QualityFloorError,
    TrainingResult,
    export_registered_version,
    load_config,
    resolve_tracking_uri,
    train_and_log,
)


@dataclass(frozen=True)
class PipelineResult:
    """Outcome of one pipeline run.

    Attributes:
        status: "promoted" or "rejected" by the gate or the PR-AUC floor. With
            ``dry_run`` it is what would have happened.
        data_md5: Data version the run used.
        model_version: Version registered by this run; None if below the floor.
        production_version: Holder of ``@production`` when the run ended.
        metrics: Validation metrics of the new model.
        reasons: One human-readable line per check.
    """

    status: Literal["promoted", "rejected", "unchanged"]
    data_md5: str
    model_version: str | None
    production_version: str | None
    metrics: dict[str, float]
    reasons: tuple[str, ...]


@task(cache_policy=NO_CACHE)
def check_data(data_path: Path) -> str:
    """Make sure the DVC data version is on disk and return its MD5."""
    return fetch_data_version(data_path)


@task(cache_policy=NO_CACHE)
def validate_data(data_path: Path) -> int:
    """Run the Pandera schema on the dataset and return its row count."""
    return len(validate_training_data(pd.read_parquet(data_path)))


@task(cache_policy=NO_CACHE)
def train_and_register(config_path: Path) -> tuple[TrainingResult, str | None]:
    """Train, log to MLflow and register @staging.

    Returns:
        The training result and, if the PR-AUC floor failed, the reason.
    """
    try:
        return train_and_log(config_path, enable_mlflow=True, run_name="pipeline"), None
    except QualityFloorError as exc:
        return exc.result, str(exc)


@task(cache_policy=NO_CACHE)
def export_onnx(config_path: Path, version: str) -> str:
    """Attach the parity-checked ONNX file to the run of ``version``."""
    return export_registered_version(config_path, version)


@task(cache_policy=NO_CACHE)
def evaluation_gate(
    config_path: Path, tracking_uri: str, version: str, dry_run: bool
) -> GateOutcome:
    """Promote ``version`` if it beats production, otherwise reject it."""
    client = MlflowClient(tracking_uri=tracking_uri)
    return run_gate(client, config_path, version=int(version), dry_run=dry_run)


@flow(name="fraudguard-train")
def train_pipeline(
    config_path: Path = CONFIG_PATH, dry_run: bool = False
) -> PipelineResult:
    """Retrain on the current data version and let the gate decide.

    A rejection is a normal result; data, training or registry problems raise.

    Args:
        config_path: Training config (dataset, model, gate and MLflow settings).
        dry_run: The gate changes nothing. The new version is still trained,
            registered and given ``@staging``.

    Returns:
        What happened to the version this run registered.
    """
    logger = get_run_logger()
    cfg = load_config(config_path)
    data_path = Path(cfg["data"]["input_path"])
    tracking_uri = resolve_tracking_uri(cfg["mlflow"])

    data_md5 = check_data(data_path)
    logger.info("Data version %s: %d valid rows", data_md5, validate_data(data_path))

    training, floor_failure = train_and_register(config_path)
    if floor_failure is None:
        logger.info("ONNX %s", export_onnx(config_path, training.model_version))
        outcome = evaluation_gate(
            config_path, tracking_uri, training.model_version, dry_run
        )
        status, reasons = outcome.status, outcome.reasons
    else:
        status, reasons = "rejected", (floor_failure,)

    client = MlflowClient(tracking_uri=tracking_uri)
    production = None
    if client.search_registered_models(
        f"name='{cfg['mlflow']['registered_model_name']}'"
    ):
        aliases = client.get_registered_model(
            cfg["mlflow"]["registered_model_name"]
        ).aliases
        production = aliases.get(PRODUCTION_ALIAS)

    result = PipelineResult(
        status=status,
        data_md5=data_md5,
        model_version=training.model_version,
        production_version=None if production is None else str(production),
        metrics=training.metrics,
        reasons=reasons,
    )
    for reason in result.reasons:
        logger.info(reason)
    logger.info(
        "Version %s %s%s; @%s is %s",
        result.model_version,
        result.status,
        " (dry run)" if dry_run else "",
        PRODUCTION_ALIAS,
        result.production_version,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. A rejection exits 0; errors raise."""
    parser = argparse.ArgumentParser(description="Run the training pipeline.")
    parser.add_argument(
        "--config", type=Path, default=CONFIG_PATH, help="Training config file."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="The gate changes nothing."
    )
    args = parser.parse_args(argv)
    # MLflow prints emoji, which a cp1252 Windows console cannot encode.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    train_pipeline(config_path=args.config, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
