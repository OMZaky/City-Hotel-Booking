from __future__ import annotations

import gc
import json
from collections.abc import Iterable
from typing import Any

import joblib
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline

from hotel_ml.classification.bagging import build_bagging
from hotel_ml.classification.hybrid_tabm_xgb import build_hybrid_tabm_xgb
from hotel_ml.classification.knn import build_knn
from hotel_ml.classification.logreg import build_logreg
from hotel_ml.classification.mlp import build_mlp
from hotel_ml.classification.random_forest import build_random_forest
from hotel_ml.classification.tabm import build_tabm
from hotel_ml.classification.xgboost import build_xgboost
from hotel_ml.config import get_figures_dir, get_outputs_dir
from hotel_ml.data import load_task_datasets
from hotel_ml.evaluation import (
    evaluate_classification,
    plot_confusion_matrix,
    plot_roc_pr_curves,
    write_json,
)
from hotel_ml.registry import get_artifact_path, get_model, get_models


def build_classification_model(model_id: str, *, scale_pos_weight: float = 1.41) -> Pipeline:
    if model_id == "xgboost_balanced":
        return build_xgboost(scale_pos_weight)
    if model_id == "xgboost_calibrated":
        return build_xgboost(1.0)
    builders = {
        "random_forest": build_random_forest,
        "mlp": build_mlp,
        "mlp_tabm": build_tabm,
        "hybrid_tabm_xgb": build_hybrid_tabm_xgb,
        "bagging": build_bagging,
        "logreg": build_logreg,
        "knn": build_knn,
    }
    if model_id not in builders:
        raise KeyError(f"Unknown classification model_id: {model_id}")
    return builders[model_id]()


def train_classification_models(model_ids: Iterable[str] | None = None) -> dict[str, Any]:
    selected = list(model_ids) if model_ids is not None else [s.model_id for s in get_models("classification")]
    ds = load_task_datasets("classification")
    y_ft = ds.y_final_train.astype(int).to_numpy()
    y_te = ds.y_test.astype(int).to_numpy()
    spw = float((y_ft == 0).sum() / (y_ft == 1).sum())

    out_dir = get_outputs_dir("classification")
    metrics_path = out_dir / "model_metrics.json"
    all_metrics: dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    trained_results: dict[str, Any] = {}
    roc_curves: dict[str, tuple[Any, Any]] = {}

    for mid in selected:
        spec = get_model("classification", mid)
        est = build_classification_model(mid, scale_pos_weight=spw)
        est.fit(ds.X_final_train, y_ft)
        prob = est.predict_proba(ds.X_test)[:, 1]
        pred = (prob >= 0.50).astype(int)
        metrics = evaluate_classification(y_te, pred, prob)

        art_path = get_artifact_path(spec)
        joblib.dump(est, art_path)
        del est
        gc.collect()

        all_metrics[mid] = metrics
        trained_results[mid] = {"model": spec.display_name, "metrics": metrics, "artifact": str(art_path)}

        if mid == "xgboost_balanced":
            plot_confusion_matrix(confusion_matrix(y_te, pred), title="XGBoost Balanced Test Confusion Matrix (t=0.50)", save_path=get_figures_dir() / "clf_xgb_confusion_matrix.png")
            roc_curves[f"XGBoost Balanced (spw={spw:.2f})"] = (y_te, prob)
        elif mid == "xgboost_calibrated":
            roc_curves["XGBoost Calibrated (spw=1.0)"] = (y_te, prob)

    if roc_curves:
        plot_roc_pr_curves(roc_curves, title="Classification XGBoost Champions", save_path=get_figures_dir() / "clf_xgb_roc_pr.png")

    write_json(metrics_path, all_metrics)
    return trained_results
