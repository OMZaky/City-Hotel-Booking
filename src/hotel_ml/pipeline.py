"""End-to-end training orchestrator delegating to modular per-task pipelines."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from hotel_ml.config import resolve_path
from hotel_ml.data import regenerate_processed_datasets
from hotel_ml.registry import get_champion, get_models
from hotel_ml.tasks.classification import train_classification_models
from hotel_ml.tasks.clustering import train_clustering_models
from hotel_ml.tasks.regression import train_regression_models


def _resolve_task_models(task: str, models: str | Iterable[str] | Mapping[str, Iterable[str]]) -> list[str]:
    valid_ids = [s.model_id for s in get_models(task)]
    if isinstance(models, Mapping):
        chosen = list(models.get(task, []))
    elif isinstance(models, str):
        if models == "all":
            chosen = valid_ids
        elif models == "champions":
            chosen = [get_champion(task).model_id]
        else:
            chosen = [m.strip() for m in models.split(",") if m.strip() in valid_ids]
    else:
        chosen = [m for m in models if m in valid_ids]

    return chosen or [get_champion(task).model_id]


def run_all(
    tasks: Iterable[str] = ("regression", "classification", "clustering"),
    *,
    models: str | Iterable[str] | Mapping[str, Iterable[str]] = "champions",
    regenerate_data: bool = False,
) -> dict[str, Any]:
    """Run requested task pipelines sequentially and return collected metrics."""
    processed_h2 = resolve_path("data/processed/H2.csv")
    if regenerate_data or not processed_h2.exists():
        regenerate_processed_datasets(write_csvs=True)

    results: dict[str, Any] = {}
    task_set = list(tasks)
    if "regression" in task_set:
        results["regression"] = train_regression_models(_resolve_task_models("regression", models))
    if "classification" in task_set:
        results["classification"] = train_classification_models(
            _resolve_task_models("classification", models)
        )
    if "clustering" in task_set:
        results["clustering"] = train_clustering_models(_resolve_task_models("clustering", models))
    return results


__all__ = [
    "run_all",
    "train_classification_models",
    "train_clustering_models",
    "train_regression_models",
]
