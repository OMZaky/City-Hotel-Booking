from __future__ import annotations

from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from hotel_ml.preprocessing import NonNegativeRegressor, make_linear_prep


def build_ridge() -> Pipeline:
    return Pipeline(
        [
            ("prep", make_linear_prep(include_year=True, min_agent_freq=25)),
            ("model", NonNegativeRegressor(Ridge(alpha=50.0), min_value=0.0)),
        ]
    )
