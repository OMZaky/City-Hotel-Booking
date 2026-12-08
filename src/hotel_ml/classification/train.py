from __future__ import annotations

import gc
import json
from collections.abc import Iterable
from typing import Any

import joblib
from sklearn.metrics import confusion_matrix

from hotel_ml.classification.models import build_classification_model
from hotel_ml.config import get_figures_dir, get_outputs_dir
from hotel_ml.data import load_task_datasets
from hotel_ml.evaluation import (
    evaluate_classification,
    plot_confusion_matrix,
    plot_roc_pr_curves,
    write_json,
)
from hotel_ml.registry import get_artifact_path, get_model, get_models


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
