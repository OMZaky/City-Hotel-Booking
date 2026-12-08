from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from hotel_ml.preprocessing import make_linear_prep


def build_logreg() -> Pipeline:
    return Pipeline(
        [
            ("prep", make_linear_prep(include_year=False, min_agent_freq=25)),
            ("model", LogisticRegression(C=10.0, max_iter=1000, random_state=42)),
        ]
    )
