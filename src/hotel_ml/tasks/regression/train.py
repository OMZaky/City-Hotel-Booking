"""Champion training pipeline for Task A: ADR regression."""

from __future__ import annotations

import joblib
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from hotel_ml.config import get_artifacts_dir, get_figures_dir, get_outputs_dir
from hotel_ml.data import load_task_datasets
from hotel_ml.evaluation import (
    evaluate_regression,
    plot_actual_vs_predicted,
    plot_residuals,
    write_json,
)
from hotel_ml.preprocessing import (
    ResidualHybridRegressor,
    apply_training_target_cap,
    build_supervised_preprocessor,
)


def train_regression_champion() -> dict:
    """Fit Hybrid Ridge + XGBoost regressor on final_train and evaluate on test."""
    ds = load_task_datasets("regression")
    x_ft, y_ft, _ = apply_training_target_cap(
        ds.X_final_train, ds.y_final_train, upper_cap=1000.0, mode="drop"
    )
    y_te = ds.y_test.to_numpy()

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
                    drop_collinear_totals=False,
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
                    drop_collinear_totals=False,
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

    model = ResidualHybridRegressor(
        linear_estimator=lin_stage,
        residual_estimator=res_stage,
        min_value=0.0,
    )
    model.fit(x_ft, y_ft)
    preds = model.predict(ds.X_test)
    metrics = evaluate_regression(y_te, preds)

    art_path = get_artifacts_dir("regression") / "hybrid_ridge_xgb_model.joblib"
    joblib.dump(model, art_path)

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

    out_path = get_outputs_dir("regression") / "champion_metrics.json"
    summary = {"model": "Hybrid Ridge + XGBoost", "metrics": metrics, "artifact": str(art_path)}
    write_json(out_path, summary)
    return summary
