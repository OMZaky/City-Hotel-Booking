from __future__ import annotations

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from hotel_ml.preprocessing import (
    ResidualHybridRegressor,
    make_linear_prep,
    make_tree_prep,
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
