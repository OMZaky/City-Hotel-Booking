"""CLI entrypoint to regenerate City Hotel ML models, metrics, and figures."""

from __future__ import annotations

import argparse
import json

from hotel_ml.pipeline import run_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export City Hotel ML models.")
    parser.add_argument(
        "--task",
        choices=["all", "regression", "classification", "clustering"],
        default="all",
        help="Which task pipeline to run (default: all).",
    )
    parser.add_argument(
        "--models",
        default="champions",
        help="Model selection: 'champions' (default), 'all', or comma-separated model IDs.",
    )
    parser.add_argument(
        "--regenerate-data",
        action="store_true",
        help="Rebuild cleaned/split CSVs from data/raw/H2.csv first.",
    )
    args = parser.parse_args()

    tasks = ("regression", "classification", "clustering") if args.task == "all" else (args.task,)
    summary = run_all(tasks, models=args.models, regenerate_data=args.regenerate_data)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
