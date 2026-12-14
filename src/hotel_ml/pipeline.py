from hotel_ml.classification import train_classification_models
from hotel_ml.clustering import train_clustering_models
from hotel_ml.config import resolve_path
from hotel_ml.data import regenerate_processed_datasets
from hotel_ml.registry import get_champion, get_models
from hotel_ml.regression import train_regression_models


def _resolve_task_models(task, models):
    valid = []
    for s in get_models(task):
        valid.append(s.model_id)

    chosen = []
    if isinstance(models, dict):
        chosen = list(models.get(task, []))
    elif models == "all":
        chosen = valid
    elif models == "champions":
        chosen = [get_champion(task).model_id]
    elif isinstance(models, str):
        for item in models.split(","):
            name = item.strip()
            if name in valid:
                chosen.append(name)
    else:
        for m in models:
            if m in valid:
                chosen.append(m)

    if not chosen:
        return [get_champion(task).model_id]
    return chosen


def run_all(tasks=("regression", "classification", "clustering"), models="champions", regenerate_data=False):
    if regenerate_data or not resolve_path("data/processed/H2.csv").exists():
        regenerate_processed_datasets(write_csvs=True)

    trainers = {
        "regression": train_regression_models,
        "classification": train_classification_models,
        "clustering": train_clustering_models,
    }
    results = {}
    for task in tasks:
        if task in trainers:
            selected = _resolve_task_models(task, models)
            results[task] = trainers[task](selected)
    return results
