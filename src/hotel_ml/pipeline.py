"""End-to-end training orchestrator delegating to modular per-task pipelines."""

from __future__ import annotations

from collections.abc import Iterable

from hotel_ml.config import resolve_path
from hotel_ml.data import regenerate_processed_datasets
from hotel_ml.tasks.classification import train_classification_champion
from hotel_ml.tasks.clustering import train_clustering_champions
from hotel_ml.tasks.regression import train_regression_champion


def run_all(
    tasks: Iterable[str] = ("regression", "classification", "clustering"),
    *,
    regenerate_data: bool = False,
) -> dict:
    """Run requested task pipelines sequentially and return collected metrics."""
    processed_h2 = resolve_path("data/processed/H2.csv")
    if regenerate_data or not processed_h2.exists():
        regenerate_processed_datasets(write_csvs=True)

    results: dict[str, dict] = {}
    task_set = list(tasks)
    if "regression" in task_set:
        results["regression"] = train_regression_champion()
    if "classification" in task_set:
        results["classification"] = train_classification_champion()
    if "clustering" in task_set:
        results["clustering"] = train_clustering_champions()
    return results


__all__ = [
    "run_all",
    "train_classification_champion",
    "train_clustering_champions",
    "train_regression_champion",
]
