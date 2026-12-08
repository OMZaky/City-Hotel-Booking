"""Training pipelines for all registered Task A (ADR regression) models."""

from __future__ import annotations

import gc
import json
from collections.abc import Iterable
from typing import Any

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from hotel_ml.config import get_figures_dir, get_outputs_dir
from hotel_ml.data import load_task_datasets
from hotel_ml.evaluation import (
    evaluate_regression,
    plot_actual_vs_predicted,
    plot_residuals,
    write_json,
)
from hotel_ml.preprocessing import (
    NonNegativeRegressor,
    ResidualHybridRegressor,
    apply_training_target_cap,
    build_supervised_preprocessor,
)
from hotel_ml.registry import get_artifact_path, get_model_spec, get_models_for_task


def _build_hybrid() -> ResidualHybridRegressor:
    lin_stage = Pipeline(
        steps=[
            (
                "prep",
                build_supervised_preprocessor(
                    include_arrival_year=True,
                    include_arrival_month=True,
                    add_cyclical_calendar=True,
                    add_stay_guest_ratios=True,
                    scale_numeric=True,
                    sparse_output=False,
                    min_agent_frequency=50,
                    min_low_card_frequency=5,
                ),
            ),
            ("model", Ridge(alpha=200.0)),
        ]
    )
    res_stage = Pipeline(
        steps=[
            (
                "prep",
                build_supervised_preprocessor(
                    include_arrival_year=False,
                    include_arrival_month=False,
                    add_cyclical_calendar=False,
                    add_stay_guest_ratios=False,
                    scale_numeric=False,
                    sparse_output=False,
                    min_agent_frequency=100,
                    min_low_card_frequency=5,
                ),
            ),
            (
                "model",
                XGBRegressor(
                    n_estimators=600,
                    learning_rate=0.04,
                    max_depth=5,
                    min_child_weight=25,
                    subsample=0.7,
                    colsample_bytree=0.9,
                    reg_lambda=5.0,
                    tree_method="hist",
                    device="cpu",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    return ResidualHybridRegressor(
        linear_estimator=lin_stage,
        residual_estimator=res_stage,
        min_value=0.0,
    )


def build_regression_model(model_id: str) -> Any:
    """Construct the configured sklearn/XGBoost regression pipeline for model_id."""
    if model_id == "hybrid_ridge_xgb":
        return _build_hybrid()
    if model_id == "ridge":
        return Pipeline(
            steps=[
                (
                    "prep",
                    build_supervised_preprocessor(
                        include_arrival_year=True,
                        include_arrival_month=True,
                        add_cyclical_calendar=True,
                        add_stay_guest_ratios=True,
                        scale_numeric=True,
                        sparse_output=False,
                        min_agent_frequency=25,
                        min_low_card_frequency=5,
                    ),
                ),
                ("model", NonNegativeRegressor(Ridge(alpha=50.0), min_value=0.0)),
            ]
        )
    if model_id == "random_forest":
        return Pipeline(
            steps=[
                (
                    "prep",
                    build_supervised_preprocessor(
                        include_arrival_year=False,
                        include_arrival_month=False,
                        add_cyclical_calendar=True,
                        add_stay_guest_ratios=True,
                        scale_numeric=False,
                        sparse_output=False,
                        min_agent_frequency=50,
                        min_low_card_frequency=5,
                    ),
                ),
                (
                    "model",
                    NonNegativeRegressor(
                        RandomForestRegressor(
                            n_estimators=150,
                            max_depth=None,
                            min_samples_leaf=1,
                            max_features=0.3,
                            random_state=42,
                            n_jobs=-1,
                        ),
                        min_value=0.0,
                    ),
                ),
            ]
        )
    if model_id == "xgboost":
        return Pipeline(
            steps=[
                (
                    "prep",
                    build_supervised_preprocessor(
                        include_arrival_year=False,
                        include_arrival_month=False,
                        add_cyclical_calendar=True,
                        add_stay_guest_ratios=True,
                        scale_numeric=False,
                        sparse_output=False,
                        min_agent_frequency=50,
                        min_low_card_frequency=5,
                    ),
                ),
                (
                    "model",
                    NonNegativeRegressor(
                        XGBRegressor(
                            n_estimators=1000,
                            learning_rate=0.1,
                            max_depth=6,
                            reg_alpha=10.0,
                            reg_lambda=5.0,
                            tree_method="hist",
                            device="cpu",
                            random_state=42,
                            n_jobs=-1,
                        ),
                        min_value=0.0,
                    ),
                ),
            ]
        )
    if model_id == "mlp":
        return Pipeline(
            steps=[
                (
                    "prep",
                    build_supervised_preprocessor(
                        include_arrival_year=False,
                        include_arrival_month=True,
                        add_cyclical_calendar=True,
                        add_stay_guest_ratios=True,
                        scale_numeric=True,
                        sparse_output=False,
                        min_agent_frequency=100,
                        min_low_card_frequency=5,
                    ),
                ),
                (
                    "model",
                    NonNegativeRegressor(
                        MLPRegressor(
                            hidden_layer_sizes=(128,),
                            activation="relu",
                            alpha=50.0,
                            batch_size=512,
                            learning_rate_init=0.005,
                            max_iter=150,
                            tol=1e-3,
                            early_stopping=True,
                            random_state=42,
                        ),
                        min_value=0.0,
                    ),
                ),
            ]
        )
    raise KeyError(f"Unknown regression model_id: {model_id}")


def train_regression_models(model_ids: Iterable[str] | None = None) -> dict[str, Any]:
    """Train selected regression models on final_train, evaluate on test, and export artifacts."""
    selected = (
        list(model_ids)
        if model_ids is not None
        else [s.model_id for s in get_models_for_task("regression")]
    )
    ds = load_task_datasets("regression")
    x_ft, y_ft, _ = apply_training_target_cap(
        ds.X_final_train, ds.y_final_train, upper_cap=1000.0, mode="drop"
    )
    y_te = ds.y_test.to_numpy()

    out_dir = get_outputs_dir("regression")
    metrics_path = out_dir / "model_metrics.json"
    all_metrics: dict[str, Any] = (
        json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    )
    trained_results: dict[str, Any] = {}

    for mid in selected:
        spec = get_model_spec("regression", mid)
        est = build_regression_model(mid)
        est.fit(x_ft, y_ft)
        preds = est.predict(ds.X_test)
        metrics = evaluate_regression(y_te, preds)

        art_path = get_artifact_path(spec)
        joblib.dump(est, art_path)
        del est
        gc.collect()

        all_metrics[mid] = metrics
        trained_results[mid] = {
            "model": spec.display_name,
            "metrics": metrics,
            "artifact": str(art_path),
        }

        if mid == "hybrid_ridge_xgb":
            fig_dir = get_figures_dir()
            plot_actual_vs_predicted(
                y_te,
                preds,
                title="Hybrid Ridge + XGBoost Test Actual vs Predicted ADR",
                save_path=fig_dir / "reg_hybrid_actual_vs_pred.png",
            )
            plot_residuals(
                y_te,
                preds,
                title="Hybrid Ridge + XGBoost Test Diagnostics",
                save_path=fig_dir / "reg_hybrid_residuals.png",
            )
            write_json(out_dir / "champion_metrics.json", trained_results[mid])

    write_json(metrics_path, all_metrics)
    return trained_results


def train_regression_champion() -> dict[str, Any]:
    """Fit the default Hybrid Ridge + XGBoost champion regressor."""
    return train_regression_models(("hybrid_ridge_xgb",))["hybrid_ridge_xgb"]
