import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hotel_ml.pipeline import run_all


def main():
    parser = argparse.ArgumentParser(description="Train City Hotel ML models.")
    parser.add_argument(
        "--task",
        choices=["all", "regression", "classification", "clustering"],
        default="all",
    )
    parser.add_argument(
        "--models",
        default="champions",
    )
    parser.add_argument(
        "--regenerate-data",
        action="store_true",
    )
    args = parser.parse_args()

    if args.task == "all":
        tasks = ("regression", "classification", "clustering")
    else:
        tasks = (args.task,)

    summary = run_all(tasks, models=args.models, regenerate_data=args.regenerate_data)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
