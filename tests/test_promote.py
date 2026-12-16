from pathlib import Path

import pytest
from mlflow import MlflowClient

from scripts.promote_model import main, promote, rollback, select_best_version

MODEL_NAME = "fraudguard-lgbm"


def make_registry(
    tmp_path: Path, uri: str, runs: list[tuple[float, bool]]
) -> MlflowClient:
    """Create a registry with one version per ``(pr_auc, gate_passed)`` entry."""
    client = MlflowClient(tracking_uri=uri)
    exp_id = client.create_experiment(
        "promote-tests", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    client.create_registered_model(MODEL_NAME)
    for pr_auc, gate_passed in runs:
        run = client.create_run(exp_id, tags={"gate_passed": str(gate_passed).lower()})
        run_id = run.info.run_id
        client.log_metric(run_id, "pr_auc", pr_auc)
        client.create_model_version(
            MODEL_NAME, source=f"{run.info.artifact_uri}/model", run_id=run_id
        )
    return client


def alias_version(client: MlflowClient, alias: str) -> str:
    """Return the version holding ``alias`` as a string (SQL stores return ints)."""
    return str(client.get_model_version_by_alias(MODEL_NAME, alias).version)


def test_promote_archives_previous_production(
    tmp_path: Path, mlflow_tmp_uri: str
) -> None:
    client = make_registry(tmp_path, mlflow_tmp_uri, [(0.81, True), (0.84, True)])

    assert promote(client, MODEL_NAME, 1) == (None, "1")
    assert promote(client, MODEL_NAME, 2) == ("1", "2")

    assert alias_version(client, "production") == "2"
    assert alias_version(client, "previous-production") == "1"
    assert client.get_model_version(MODEL_NAME, "1").tags["lifecycle"] == "archived"
    assert client.get_model_version(MODEL_NAME, "2").tags["lifecycle"] == "production"


def test_rollback_restores_previous_version(
    tmp_path: Path, mlflow_tmp_uri: str
) -> None:
    client = make_registry(tmp_path, mlflow_tmp_uri, [(0.81, True), (0.84, True)])
    promote(client, MODEL_NAME, 1)
    promote(client, MODEL_NAME, 2)

    assert rollback(client, MODEL_NAME) == "1"

    assert alias_version(client, "production") == "1"
    assert alias_version(client, "previous-production") == "2"
    assert client.get_model_version(MODEL_NAME, "1").tags["lifecycle"] == "production"
    assert client.get_model_version(MODEL_NAME, "2").tags["lifecycle"] == "archived"


def test_promote_refuses_failed_gate_unless_forced(
    tmp_path: Path, mlflow_tmp_uri: str
) -> None:
    client = make_registry(tmp_path, mlflow_tmp_uri, [(0.84, True), (0.70, False)])

    with pytest.raises(ValueError, match="gate"):
        promote(client, MODEL_NAME, 2)
    assert promote(client, MODEL_NAME, 2, force=True) == (None, "2")


def test_select_best_version_ignores_gate_failed_runs(
    tmp_path: Path, mlflow_tmp_uri: str
) -> None:
    client = make_registry(
        tmp_path,
        mlflow_tmp_uri,
        [(0.82, True), (0.99, False), (0.85, True), (0.83, True)],
    )

    assert select_best_version(client, MODEL_NAME) == 3


def test_cli_best_then_rollback(tmp_path: Path, mlflow_tmp_uri: str) -> None:
    client = make_registry(tmp_path, mlflow_tmp_uri, [(0.81, True), (0.84, True)])
    base = ["--tracking-uri", mlflow_tmp_uri]

    assert main([*base, "--version", "1"]) == 0
    assert main([*base, "--best"]) == 0
    assert alias_version(client, "production") == "2"

    assert main([*base, "--rollback"]) == 0
    assert alias_version(client, "production") == "1"
    assert main([*base, "--version", "99"]) == 1


def test_select_best_version_stays_within_one_data_version(
    tmp_path: Path, mlflow_tmp_uri: str
) -> None:
    client = make_registry(
        tmp_path,
        mlflow_tmp_uri,
        [(0.8163, True), (0.7399, True), (0.7708, True), (0.7188, True)],
    )
    for version, data_md5 in enumerate(["a", "b", "b", "b"], start=1):
        run_id = client.get_model_version(MODEL_NAME, str(version)).run_id
        client.log_param(run_id, "data_md5", data_md5)

    assert select_best_version(client, MODEL_NAME) == 3
