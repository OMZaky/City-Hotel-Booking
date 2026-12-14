import json

import joblib

from hotel_ml.config import get_outputs_dir
from hotel_ml.data import load_task_datasets
from hotel_ml.evaluation import evaluate_regression, write_json
from hotel_ml.preprocessing import apply_training_target_cap
from hotel_ml.registry import get_artifact_path, get_model, get_models
from hotel_ml.regression.hybrid_ridge_xgb import build_hybrid_ridge_xgb
from hotel_ml.regression.mlp import build_mlp
from hotel_ml.regression.random_forest import build_random_forest
from hotel_ml.regression.ridge import build_ridge
from hotel_ml.regression.xgboost import build_xgboost

REGRESSION_BUILDERS = {
    "hybrid_ridge_xgb": build_hybrid_ridge_xgb,
    "ridge": build_ridge,
    "random_forest": build_random_forest,
    "xgboost": build_xgboost,
    "mlp": build_mlp,
}


def build_regression_model(model_id):
    return REGRESSION_BUILDERS[model_id]()


def train_regression_models(model_ids=None):
    if model_ids is not None:
        selected = list(model_ids)
    else:
        selected = []
        for s in get_models("regression"):
            selected.append(s.model_id)
    ds = load_task_datasets("regression")
    x_ft, y_ft, _ = apply_training_target_cap(ds.X_final_train, ds.y_final_train, upper_cap=1000.0)
    y_te = ds.y_test.to_numpy()

    out_dir = get_outputs_dir("regression")
    metrics_path = out_dir / "model_metrics.json"
    all_metrics = {}
    if metrics_path.exists():
        with open(metrics_path) as f:
            all_metrics = json.load(f)

    results = {}
    for mid in selected:
        spec = get_model("regression", mid)
        est = build_regression_model(mid)
        est.fit(x_ft, y_ft)
        preds = est.predict(ds.X_test)
        metrics = evaluate_regression(y_te, preds)

        art_path = get_artifact_path(spec)
        joblib.dump(est, art_path)

        all_metrics[mid] = metrics
        results[mid] = {"model": spec.display_name, "metrics": metrics, "artifact": str(art_path)}

    write_json(metrics_path, all_metrics)
    return results
