"""Add the ONNX artifact to registered model versions (backfill).

Versions trained before Week 6 have none, so they can neither be served nor gated.
Only the file is added to the version's run; nothing else changes.
"""

import argparse
import os
import sys
from pathlib import Path

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

# `python scripts/export_onnx.py` puts scripts/ (not the repo root) on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.promote_model import DEFAULT_TRACKING_URI
from src.data_versioning.dataset import DataVersionMismatchError
from src.features.engineer import build_features
from src.models.holdout import load_holdout
from src.models.onnx_export import ParityError, attach_onnx, has_onnx
from src.models.train import CONFIG_PATH, load_config


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0, or 1 if any version could not be exported."""
    parser = argparse.ArgumentParser(description="Add ONNX files to model versions.")
    parser.add_argument(
        "--version", type=int, nargs="+", required=True, help="Versions to export."
    )
    parser.add_argument(
        "--force", action="store_true", help="Replace an existing ONNX file."
    )
    parser.add_argument(
        "--config", type=Path, default=CONFIG_PATH, help="Training config file."
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
        help="MLflow tracking server URI.",
    )
    args = parser.parse_args(argv)
    # MLflow prints emoji, which a cp1252 Windows console cannot encode.
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    client = MlflowClient(tracking_uri=args.tracking_uri)
    failed = False
    try:
        cfg = load_config(args.config)
        model_name = cfg["mlflow"]["registered_model_name"]
        holdout, _ = load_holdout(cfg)
    except (ValueError, FileNotFoundError, DataVersionMismatchError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    features = build_features(holdout)

    for version in map(str, args.version):
        try:
            run_id = client.get_model_version(model_name, version).run_id
            if has_onnx(client, run_id) and not args.force:
                print(f"v{version}: already has an ONNX file")
                continue
            report = attach_onnx(client, model_name, version, features, holdout["Class"])
        except (MlflowException, ParityError) as exc:
            print(f"v{version}: ERROR: {exc}", file=sys.stderr)
            failed = True
            continue
        print(f"v{version}: exported; {report}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
