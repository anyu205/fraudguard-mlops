"""Promote a candidate model only if it beats production on the same holdout."""

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mlflow
import mlflow.lightgbm
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

# `python scripts/evaluate_gate.py` puts scripts/ (not the repo root) on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.promote_model import DEFAULT_TRACKING_URI, PRODUCTION_ALIAS, promote
from src.data_validation.schema import validate_training_data
from src.data_versioning.dataset import DataVersionMismatchError, resolve_data_md5
from src.models.evaluation_gate import (
    GateThresholds,
    LineageError,
    ModelScore,
    check_lineage,
    decide,
    score_model,
)
from src.models.train import CONFIG_PATH, load_config, split_chronological

STAGING_ALIAS = "staging"
EXIT_ERROR = 1
EXIT_REJECTED = 3  # 2 is taken: argparse uses it for usage errors


@dataclass(frozen=True)
class GateOutcome:
    """What the gate decided and the numbers behind it."""

    status: Literal["promoted", "rejected", "unchanged"]
    candidate: ModelScore | None
    production: ModelScore | None
    reasons: tuple[str, ...]


def _run_params(client: MlflowClient, model_name: str, version: str) -> dict[str, str]:
    """Return the params of the run that produced ``version``."""
    run_id = client.get_model_version(model_name, version).run_id
    return client.get_run(run_id).data.params if run_id else {}


def run_gate(
    client: MlflowClient,
    config_path: Path = CONFIG_PATH,
    version: int | None = None,
    dry_run: bool = False,
) -> GateOutcome:
    """Score candidate and production on one holdout, then promote or reject.

    Args:
        client: MLflow client bound to the tracking server.
        config_path: Training config; defines the dataset, split and thresholds.
        version: Candidate version; None means the ``@staging`` version.
        dry_run: Evaluate and report, but change nothing in the registry.

    Returns:
        The outcome. With ``dry_run`` the status is what would have happened.

    Raises:
        LookupError: No version given and nothing holds ``@staging``.
        LineageError: A model cannot be scored fairly on this holdout.
        DataVersionMismatchError: The data file does not match its .dvc pointer.
        MlflowException: The version is missing or the server is unreachable.
    """
    cfg = load_config(config_path)
    model_name = cfg["mlflow"]["registered_model_name"]
    thresholds = GateThresholds(**cfg["evaluation_gate"])
    train_ratio = float(cfg["data"]["train_ratio"])
    data_path = Path(cfg["data"]["input_path"])

    # SQL stores return int versions, HTTP returns str: compare as str.
    aliases = {
        alias: str(number)
        for alias, number in client.get_registered_model(model_name).aliases.items()
    }
    candidate_version = (
        str(version) if version is not None else aliases.get(STAGING_ALIAS)
    )
    if candidate_version is None:
        raise LookupError(
            f"'{model_name}' has no @{STAGING_ALIAS} version; train a model first or "
            "pass --version"
        )
    production_version = aliases.get(PRODUCTION_ALIAS)
    if candidate_version == production_version:
        return GateOutcome(
            "unchanged", None, None, (f"v{candidate_version} is already in production",)
        )

    data_md5 = resolve_data_md5(data_path)
    df = validate_training_data(pd.read_parquet(data_path))
    _, holdout = split_chronological(df, train_ratio)
    holdout_start = float(holdout["Time"].min())

    candidate_params = _run_params(client, model_name, candidate_version)
    check_lineage("candidate", candidate_params, holdout_start, data_md5=data_md5)
    if float(candidate_params["train_ratio"]) != train_ratio:
        raise LineageError(
            f"The candidate used train_ratio={candidate_params['train_ratio']} but the "
            f"config says {train_ratio}"
        )
    if production_version is not None:
        production_params = _run_params(client, model_name, production_version)
        check_lineage("production", production_params, holdout_start)

    # load_model resolves models:/ through the global URI, not through `client`.
    mlflow.set_tracking_uri(client.tracking_uri)

    def score(model_version: str) -> ModelScore:
        model = mlflow.lightgbm.load_model(f"models:/{model_name}/{model_version}")
        return score_model(model_version, model, holdout, thresholds.latency_samples)

    candidate = score(candidate_version)
    production = score(production_version) if production_version is not None else None
    decision = decide(candidate, production, thresholds)
    status: Literal["promoted", "rejected"] = (
        "promoted" if decision.passed else "rejected"
    )

    if not dry_run:
        # Promote first, so the tag never claims a promotion that did not happen.
        if decision.passed:
            promote(client, model_name, int(candidate_version))
        tags = {
            "gate_decision": status,
            "gate_pr_auc": f"{candidate.pr_auc:.4f}",
            "gate_latency_p95_ms": f"{candidate.latency_p95_ms:.1f}",
            "gate_data_md5": data_md5,
            "gate_production_version": production.version if production else "none",
            "gate_production_pr_auc": (
                f"{production.pr_auc:.4f}" if production else "none"
            ),
        }
        for key, value in tags.items():
            client.set_model_version_tag(model_name, candidate_version, key, value)

    return GateOutcome(status, candidate, production, decision.reasons)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Promote a candidate only if it beats production on the same holdout."
    )
    parser.add_argument(
        "--version", type=int, help="Candidate version (default: @staging)."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Evaluate without changing the registry."
    )
    parser.add_argument(
        "--config", type=Path, default=CONFIG_PATH, help="Training config file."
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
        help="MLflow tracking server URI.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 (promoted/unchanged), 3 (rejected) or 1 (error)."""
    args = build_parser().parse_args(argv)
    client = MlflowClient(tracking_uri=args.tracking_uri)
    try:
        outcome = run_gate(
            client, args.config, version=args.version, dry_run=args.dry_run
        )
    except (
        LookupError,
        ValueError,
        LineageError,
        DataVersionMismatchError,
        FileNotFoundError,
        MlflowException,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_ERROR

    for reason in outcome.reasons:
        print(reason)
    suffix = " (dry run, nothing changed)" if args.dry_run else ""
    label = f"v{outcome.candidate.version} " if outcome.candidate else ""
    print(f"GATE: {label}{outcome.status.upper()}{suffix}")
    return EXIT_REJECTED if outcome.status == "rejected" else 0


if __name__ == "__main__":
    sys.exit(main())
