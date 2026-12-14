import json

import joblib

from hotel_ml.classification.bagging import build_bagging
from hotel_ml.classification.knn import build_knn
from hotel_ml.classification.logreg import build_logreg
from hotel_ml.classification.mlp import build_mlp
from hotel_ml.classification.random_forest import build_random_forest
from hotel_ml.classification.xgboost import build_xgboost
from hotel_ml.config import get_outputs_dir
from hotel_ml.data import load_task_datasets
from hotel_ml.evaluation import evaluate_classification, write_json
from hotel_ml.registry import get_artifact_path, get_model, get_models


def build_classification_model(model_id, scale_pos_weight=1.41):
    if model_id == "xgboost_balanced":
        return build_xgboost(scale_pos_weight)
    if model_id == "xgboost_calibrated":
        return build_xgboost(1.0)
    builders = {
        "random_forest": build_random_forest,
        "mlp": build_mlp,
        "bagging": build_bagging,
        "logreg": build_logreg,
        "knn": build_knn,
    }
    return builders[model_id]()


def train_classification_models(model_ids=None):
    if model_ids is not None:
        selected = list(model_ids)
    else:
        selected = []
        for s in get_models("classification"):
            selected.append(s.model_id)
    ds = load_task_datasets("classification")
    y_ft = ds.y_final_train.astype(int).to_numpy()
    y_te = ds.y_test.to_numpy().astype(int)
    spw = float((y_ft == 0).sum() / (y_ft == 1).sum())

    out_dir = get_outputs_dir("classification")
    metrics_path = out_dir / "model_metrics.json"
    all_metrics = {}
    if metrics_path.exists():
        with open(metrics_path) as f:
            all_metrics = json.load(f)

    results = {}
    for mid in selected:
        spec = get_model("classification", mid)
        est = build_classification_model(mid, scale_pos_weight=spw)
        est.fit(ds.X_final_train, y_ft)
        prob = est.predict_proba(ds.X_test)[:, 1]
        pred = (prob >= 0.50).astype(int)
        metrics = evaluate_classification(y_te, pred, prob)

        art_path = get_artifact_path(spec)
        joblib.dump(est, art_path)

        all_metrics[mid] = metrics
        results[mid] = {"model": spec.display_name, "metrics": metrics, "artifact": str(art_path)}

    write_json(metrics_path, all_metrics)
    return results
