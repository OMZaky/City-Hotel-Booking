from __future__ import annotations

from sklearn.ensemble import BaggingClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from hotel_ml.preprocessing import make_tree_prep


def build_bagging() -> Pipeline:
    return Pipeline(
        [
            ("prep", make_tree_prep(include_month=True, min_agent_freq=50)),
            (
                "model",
                BaggingClassifier(
                    estimator=DecisionTreeClassifier(max_depth=10, min_samples_leaf=5, random_state=42),
                    n_estimators=200,
                    max_samples=0.5,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
