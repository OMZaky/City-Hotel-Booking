from __future__ import annotations

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from hotel_ml.preprocessing import NonNegativeRegressor, make_tree_prep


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
