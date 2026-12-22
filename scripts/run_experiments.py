"""Run the 5-configuration LightGBM sweep and print a comparison table."""

import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

# `python scripts/run_experiments.py` puts scripts/ (not the repo root) on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.train import run_training

METRIC_COLUMNS = ("pr_auc", "roc_auc", "precision", "recall", "f1")

EXPERIMENTS: list[dict[str, Any]] = [
    {
        "run_name": "exp-01-baseline",
        "max_scale_pos_weight": 3.0,
        "params": {
            "n_estimators": 200,
            "learning_rate": 0.03,
            "max_depth": 6,
            "num_leaves": 15,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
        },
    },
    {
        "run_name": "exp-02-deeper-trees",
        "max_scale_pos_weight": 3.0,
        "params": {
            "n_estimators": 250,
            "learning_rate": 0.03,
            "max_depth": 8,
            "num_leaves": 31,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
        },
    },
    {
        "run_name": "exp-03-higher-lr",
        "max_scale_pos_weight": 3.0,
        "params": {
            "n_estimators": 150,
            "learning_rate": 0.05,
            "max_depth": 6,
            "num_leaves": 15,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
        },
    },
    {
        "run_name": "exp-04-stronger-weight",
        "max_scale_pos_weight": 5.0,
        "params": {
            "n_estimators": 250,
            "learning_rate": 0.03,
            "max_depth": 6,
            "num_leaves": 15,
            "reg_alpha": 1.0,
            "reg_lambda": 5.0,
        },
    },
    {
        "run_name": "exp-05-conservative-reg",
        "max_scale_pos_weight": 2.5,
        "params": {
            "n_estimators": 300,
            "learning_rate": 0.02,
            "max_depth": 5,
            "num_leaves": 12,
            "reg_alpha": 2.0,
            "reg_lambda": 8.0,
        },
    },
]


def run_sweep(
    experiments: list[dict[str, Any]], console: Console
) -> list[dict[str, Any]]:
    """Train every configuration; a failed PR-AUC gate must not stop the sweep.

    Returns:
        One dict per experiment: ``run_name``, ``metrics`` (None if the gate
        failed) and ``gate_passed``.
    """
    results: list[dict[str, Any]] = []
    for exp in experiments:
        name = exp["run_name"]
        try:
            metrics = run_training(
                param_overrides=exp["params"],
                max_scale_pos_weight=exp["max_scale_pos_weight"],
                run_name=name,
                enable_mlflow=True,
            )
        except ValueError as exc:
            console.print(f"{name}: gate failed ({exc})", style="yellow", markup=False)
            results.append({"run_name": name, "metrics": None, "gate_passed": False})
        else:
            results.append({"run_name": name, "metrics": metrics, "gate_passed": True})
    return results


def build_summary_table(results: list[dict[str, Any]]) -> Table:
    """Build the comparison table; the best PR-AUC among passed runs is highlighted."""
    passed = [r for r in results if r["metrics"] is not None]
    best_name = (
        max(passed, key=lambda r: r["metrics"]["pr_auc"])["run_name"]
        if passed
        else None
    )

    table = Table(title="Hyperparameter sweep (validation split)")
    table.add_column("run_name", no_wrap=True)
    for column in METRIC_COLUMNS:
        table.add_column(column, justify="right")
    table.add_column("gate_passed", justify="center")

    for r in results:
        metrics = r["metrics"]
        cells = [f"{metrics[c]:.4f}" if metrics else "-" for c in METRIC_COLUMNS]
        table.add_row(
            r["run_name"],
            *cells,
            "true" if r["gate_passed"] else "false",
            style="bold green" if r["run_name"] == best_name else None,
        )
    return table


def main() -> int:
    """Run the sweep and print the table.

    Returns:
        0 if at least one run passed the gate, otherwise 1.
    """
    # MLflow prints emoji; a cp1252 stdout (Windows, redirected) would raise
    # UnicodeEncodeError, a ValueError that run_sweep would misreport as a gate failure.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    console = Console()
    results = run_sweep(EXPERIMENTS, console)
    console.print(build_summary_table(results))
    return 0 if any(r["gate_passed"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
