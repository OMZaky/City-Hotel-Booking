"""Cancellation classifiers (xgboost_balanced, random_forest, logreg, mlp, knn), scripted from notebooks/classification.

Same recipe as the notebooks: one-hot the categoricals, scale everything, fit the model.
The year is dropped, so arrival timing comes from the month (plus week number and day).
Only columns the GUI booking form provides are used.
"""

import json

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hotel_ml.config import get_outputs_dir, resolve_path
from hotel_ml.data import load_task_datasets, regenerate_processed_datasets
from hotel_ml.evaluation import evaluate_classification, write_json
from hotel_ml.registry import get_artifact_path, get_model

NUM_COLS = ["LeadTime", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "StaysInWeekendNights",
            "StaysInWeekNights", "Adults", "Children", "Babies"]
CAT_COLS = ["ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel",
            "ReservedRoomType", "CustomerType"]


def make_pipeline(model):
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    return Pipeline([("prep", prep), ("ss", StandardScaler()), ("model", model)])


def train_and_save(model_id, pipe):
    """Fit on the final training split, score on the test split, save the artifact and metrics."""
    if not resolve_path("data/processed/final_train.csv").exists():
        regenerate_processed_datasets(write_csvs=True)
    ds = load_task_datasets("classification")
    pipe.fit(ds.X_final_train, ds.y_final_train.astype(int))

    prob = pipe.predict_proba(ds.X_test)[:, 1]
    metrics = evaluate_classification(ds.y_test.astype(int), (prob >= 0.5).astype(int), prob)

    art_path = get_artifact_path(get_model("classification", model_id))
    joblib.dump(pipe, art_path)

    metrics_path = get_outputs_dir("classification") / "model_metrics.json"
    all_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    all_metrics[model_id] = metrics
    write_json(metrics_path, all_metrics)

    print(f"{model_id}: test accuracy {metrics['accuracy']:.4f}, ROC-AUC {metrics['roc_auc']:.4f} -> {art_path}")
    return {"metrics": metrics, "artifact": str(art_path)}


def train_classification_models(model_ids=("xgboost_balanced", "random_forest", "logreg", "mlp", "knn")):
    from hotel_ml.classification import knn, logreg, mlp, random_forest, xgboost

    builders = {
        "xgboost_balanced": xgboost.build_xgboost,
        "random_forest": random_forest.build,
        "logreg": logreg.build,
        "mlp": mlp.build,
        "knn": knn.build_knn,
    }
    results = {mid: train_and_save(mid, builders[mid]()) for mid in model_ids}

    # confusion matrix + ROC/PR figures for the GUI (reports/figures/clf_<model_id>_*.png)
    from hotel_ml.classification.figures import save_classification_figures
    save_classification_figures(list(model_ids))
    return results
