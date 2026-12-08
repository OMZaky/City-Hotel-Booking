from __future__ import annotations

from typing import Any

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from hotel_ml.preprocessing import (
    NonNegativeRegressor,
    ResidualHybridRegressor,
    make_linear_prep,
    make_tree_prep,
)


def build_ridge() -> Pipeline:
    return Pipeline(
        [
            ("prep", make_linear_prep(include_year=True, min_agent_freq=25)),
            ("model", NonNegativeRegressor(Ridge(alpha=50.0), min_value=0.0)),
        ]
    )


def build_random_forest() -> Pipeline:
    return Pipeline(
        [
            ("prep", make_tree_prep(include_month=False, add_cyclical=True, add_ratios=True, min_agent_freq=50)),
            (
                "model",
                NonNegativeRegressor(
                    RandomForestRegressor(n_estimators=150, min_samples_leaf=1, max_features=0.3, random_state=42, n_jobs=-1),
                    min_value=0.0,
                ),
            ),
        ]
    )


def build_xgboost() -> Pipeline:
    return Pipeline(
        [
            ("prep", make_tree_prep(include_month=False, add_cyclical=True, add_ratios=True, min_agent_freq=50)),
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


def build_mlp() -> Pipeline:
    return Pipeline(
        [
            ("prep", make_linear_prep(include_year=False, min_agent_freq=100)),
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


def build_hybrid_ridge_xgb() -> ResidualHybridRegressor:
    lin_stage = Pipeline([("prep", make_linear_prep(include_year=True, min_agent_freq=50)), ("model", Ridge(alpha=200.0))])
    res_stage = Pipeline(
        [
            ("prep", make_tree_prep(include_month=False, add_cyclical=False, add_ratios=False, min_agent_freq=100)),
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
    return ResidualHybridRegressor(linear_estimator=lin_stage, residual_estimator=res_stage, min_value=0.0)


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
