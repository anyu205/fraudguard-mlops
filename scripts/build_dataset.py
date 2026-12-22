"""Write data/processed/transactions.parquet from one or more time-ordered splits."""

import argparse
import sys
from pathlib import Path

# `python scripts/build_dataset.py` puts scripts/ (not the repo root) on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_versioning.dataset import merge_splits

DEFAULT_OUTPUT = Path("data/processed/transactions.parquet")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns 0 on success, 1 on a handled error."""
    parser = argparse.ArgumentParser(
        description="Build the versioned training dataset."
    )
    parser.add_argument(
        "--parts",
        type=Path,
        nargs="+",
        required=True,
        help="Parquet splits to concatenate, oldest first.",
    )
    parser.add_argument(
        "--shift-by-days",
        type=Path,
        nargs="+",
        default=[],
        help="Splits from --parts to move later by whole days so they follow the "
        "previous split (needed for the drift split; features do not change).",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="Destination parquet file."
    )
    args = parser.parse_args(argv)

    try:
        df = merge_splits(args.parts, shift_by_days=args.shift_by_days)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)
    print(f"Wrote {len(df):,} rows ({int(df['Class'].sum())} frauds) to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
