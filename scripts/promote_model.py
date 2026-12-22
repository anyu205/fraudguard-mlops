"""Promote, roll back and archive FraudGuard model versions in the MLflow Registry."""

import argparse
import os
import sys
from collections.abc import Iterator
from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException

# `python scripts/promote_model.py` puts scripts/ (not the repo root) on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.onnx_export import has_onnx

DEFAULT_MODEL_NAME = "fraudguard-lgbm"
DEFAULT_TRACKING_URI = "http://localhost:5000"
PRODUCTION_ALIAS = "production"
PREVIOUS_ALIAS = "previous-production"


def _get_by_alias(
    client: MlflowClient, model_name: str, alias: str
) -> ModelVersion | None:
    """Return the version holding ``alias``, or None if the alias is not set."""
    version = client.get_registered_model(model_name).aliases.get(alias)
    if version is None:
        return None
    return client.get_model_version(model_name, str(version))


def _iter_versions(client: MlflowClient, model_name: str) -> Iterator[ModelVersion]:
    """Yield every registered version of ``model_name``, following result pages."""
    page_token: str | None = None
    while True:
        page = client.search_model_versions(
            filter_string=f"name='{model_name}'", page_token=page_token
        )
        yield from page
        page_token = page.token
        if not page_token:
            return


def _gate_passed_tag(client: MlflowClient, mv: ModelVersion) -> str | None:
    """Return the ``gate_passed`` tag of the run that produced ``mv`` (None if unknown)."""
    if not mv.run_id:
        return None
    return client.get_run(mv.run_id).data.tags.get("gate_passed")


def select_best_version(
    client: MlflowClient, model_name: str, metric: str = "pr_auc"
) -> int:
    """Pick the best gate-passed version trained on the newest data version.

    Stored metrics are only comparable within one data version, because each
    version has its own holdout. Use ``scripts/evaluate_gate.py`` to compare
    models trained on different data.

    Args:
        client: MLflow client bound to the tracking server.
        model_name: Registered model name.
        metric: Run metric to maximise.

    Returns:
        The winning version number. Ties go to the newest version.

    Raises:
        ValueError: No version has a run with ``gate_passed="true"`` and the metric.
    """
    eligible: list[tuple[int, float, str | None]] = []
    for mv in _iter_versions(client, model_name):
        if not mv.run_id:
            continue
        run = client.get_run(mv.run_id)
        score = run.data.metrics.get(metric)
        if run.data.tags.get("gate_passed") != "true" or score is None:
            continue
        eligible.append((int(mv.version), score, run.data.params.get("data_md5")))
    if not eligible:
        raise ValueError(
            f"No gate-passed version of '{model_name}' has metric '{metric}'."
        )

    newest_md5 = max(eligible, key=lambda item: item[0])[2]
    comparable = [item for item in eligible if item[2] == newest_md5]
    return max(comparable, key=lambda item: (item[1], item[0]))[0]


def promote(
    client: MlflowClient,
    model_name: str,
    version: int,
    alias: str = PRODUCTION_ALIAS,
    force: bool = False,
) -> tuple[str | None, str]:
    """Point ``alias`` at ``version`` and archive the previous production holder.

    Args:
        client: MLflow client bound to the tracking server.
        model_name: Registered model name.
        version: Version number to promote.
        alias: Alias to move (archiving only happens for ``production``).
        force: Promote even if the run has ``gate_passed="false"``.

    Returns:
        ``(previous, new)``: the version that held ``alias`` before (None if
        nobody did) and the version that holds it now, both as strings.

    Raises:
        ValueError: The run failed the PR-AUC gate and ``force`` is False.
        MlflowException: The version does not exist or the server is unreachable.
    """
    target = client.get_model_version(model_name, str(version))
    if _gate_passed_tag(client, target) == "false" and not force:
        raise ValueError(
            f"Version {target.version} failed the PR-AUC gate (gate_passed=false); "
            "use --force to promote it anyway."
        )

    current = _get_by_alias(client, model_name, alias)
    previous = str(current.version) if current is not None else None
    new = str(target.version)
    if previous == new:
        return previous, new

    if alias == PRODUCTION_ALIAS:
        if previous is not None:
            client.set_registered_model_alias(model_name, PREVIOUS_ALIAS, previous)
            client.set_model_version_tag(model_name, previous, "lifecycle", "archived")
        client.set_model_version_tag(model_name, new, "lifecycle", "production")
    client.set_registered_model_alias(model_name, alias, new)
    return previous, new


def rollback(client: MlflowClient, model_name: str) -> str:
    """Re-point ``production`` to the version holding ``previous-production``.

    The version that was in production becomes the new ``previous-production``
    (so a second rollback undoes the first).

    Returns:
        The version now in production, as a string.

    Raises:
        LookupError: Nothing holds ``previous-production``.
    """
    target = _get_by_alias(client, model_name, PREVIOUS_ALIAS)
    if target is None:
        raise LookupError(
            f"'{model_name}' has no @{PREVIOUS_ALIAS} version to roll back to."
        )

    restored = str(target.version)
    current = _get_by_alias(client, model_name, PRODUCTION_ALIAS)
    client.set_registered_model_alias(model_name, PRODUCTION_ALIAS, restored)
    client.set_model_version_tag(model_name, restored, "lifecycle", "production")
    if current is not None:
        demoted = str(current.version)
        client.set_registered_model_alias(model_name, PREVIOUS_ALIAS, demoted)
        client.set_model_version_tag(model_name, demoted, "lifecycle", "archived")
    else:
        client.delete_registered_model_alias(model_name, PREVIOUS_ALIAS)
    return restored


def _warn_without_onnx(client: MlflowClient, model_name: str, version: str) -> None:
    """Warn that the API cannot load a version without an ONNX artifact."""
    if not has_onnx(client, client.get_model_version(model_name, version).run_id):
        print(
            f"WARNING: v{version} has no ONNX artifact, so the API cannot serve it; "
            f"run `make onnx v={version}` before restarting the API.",
            file=sys.stderr,
        )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Promote or roll back a registered model."
    )
    parser.add_argument(
        "--model-name", default=DEFAULT_MODEL_NAME, help="Registered model name."
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--version", type=int, help="Promote this version number.")
    action.add_argument(
        "--best",
        action="store_true",
        help="Promote the best gate-passed PR-AUC on the newest data version.",
    )
    action.add_argument(
        "--rollback",
        action="store_true",
        help="Restore the @previous-production version.",
    )
    parser.add_argument(
        "--alias", default=PRODUCTION_ALIAS, help="Alias to move (default: production)."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow promoting a version whose gate_passed is false.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
        help="MLflow tracking server URI.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point.

    Returns:
        Process exit code: 0 on success, 1 on a handled error.
    """
    args = build_parser().parse_args(argv)
    client = MlflowClient(tracking_uri=args.tracking_uri)
    try:
        if args.rollback:
            restored = rollback(client, args.model_name)
            print(f"Rolled back: @{PRODUCTION_ALIAS} is now v{restored}")
            _warn_without_onnx(client, args.model_name, restored)
            return 0
        version = args.version
        if args.best:
            version = select_best_version(client, args.model_name)
        previous, new = promote(
            client, args.model_name, version, alias=args.alias, force=args.force
        )
    except (ValueError, LookupError, MlflowException) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    before = f"v{previous}" if previous is not None else "(none)"
    if previous == new:
        print(f"@{args.alias} is already v{new}; nothing to do.")
    else:
        print(f"@{args.alias}: {before} -> v{new}")
    if args.alias == PRODUCTION_ALIAS:
        _warn_without_onnx(client, args.model_name, new)
    return 0


if __name__ == "__main__":
    sys.exit(main())
