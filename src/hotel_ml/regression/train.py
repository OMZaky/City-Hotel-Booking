from __future__ import annotations

import gc
import json
from collections.abc import Iterable
from typing import Any

import joblib

from hotel_ml.config import get_figures_dir, get_outputs_dir
from hotel_ml.data import load_task_datasets
from hotel_ml.evaluation import (
    evaluate_regression,
    plot_actual_vs_predicted,
    plot_residuals,
    write_json,
)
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


def build_regression_model(model_id: str) -> Any:
    if model_id not in REGRESSION_BUILDERS:
        raise KeyError(f"Unknown regression model_id: {model_id}")
    return REGRESSION_BUILDERS[model_id]()


def train_regression_models(model_ids: Iterable[str] | None = None) -> dict[str, Any]:
    selected = list(model_ids) if model_ids is not None else [s.model_id for s in get_models("regression")]
    ds = load_task_datasets("regression")
    x_ft, y_ft, _ = apply_training_target_cap(ds.X_final_train, ds.y_final_train, upper_cap=1000.0, mode="drop")
    y_te = ds.y_test.to_numpy()

    out_dir = get_outputs_dir("regression")
    metrics_path = out_dir / "model_metrics.json"
    all_metrics: dict[str, Any] = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    trained_results: dict[str, Any] = {}

    for mid in selected:
        spec = get_model("regression", mid)
        est = build_regression_model(mid)
        est.fit(x_ft, y_ft)
        preds = est.predict(ds.X_test)
        metrics = evaluate_regression(y_te, preds)

        art_path = get_artifact_path(spec)
        joblib.dump(est, art_path)
        del est
        gc.collect()

        all_metrics[mid] = metrics
        trained_results[mid] = {"model": spec.display_name, "metrics": metrics, "artifact": str(art_path)}

        if mid == "hybrid_ridge_xgb":
            fig_dir = get_figures_dir()
            plot_actual_vs_predicted(y_te, preds, title="Hybrid Ridge + XGBoost Test Actual vs Predicted ADR", save_path=fig_dir / "reg_hybrid_actual_vs_pred.png")
            plot_residuals(y_te, preds, title="Hybrid Ridge + XGBoost Test Diagnostics", save_path=fig_dir / "reg_hybrid_residuals.png")

    write_json(metrics_path, all_metrics)
    return trained_results
