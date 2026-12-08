from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from hotel_ml.preprocessing import make_tree_prep


def build_random_forest() -> Pipeline:
    return Pipeline(
        [
            ("prep", make_tree_prep(include_month=True, min_agent_freq=10)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=12,
                    min_samples_leaf=1,
                    max_features=0.5,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
