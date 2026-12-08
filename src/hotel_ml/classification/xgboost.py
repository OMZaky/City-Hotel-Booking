from __future__ import annotations

from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from hotel_ml.preprocessing import make_tree_prep


def build_xgboost(scale_pos_weight: float = 1.41) -> Pipeline:
    return Pipeline(
        [
            ("prep", make_tree_prep(include_month=True, min_agent_freq=20)),
            (
                "model",
                XGBClassifier(
                    n_estimators=1200,
                    learning_rate=0.008,
                    max_depth=5,
                    min_child_weight=8,
                    subsample=0.75,
                    colsample_bytree=0.75,
                    reg_alpha=0.1,
                    reg_lambda=8.0,
                    gamma=0.1,
                    scale_pos_weight=scale_pos_weight,
                    tree_method="hist",
                    device="cpu",
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
