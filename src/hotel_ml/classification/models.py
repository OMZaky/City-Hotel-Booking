from __future__ import annotations

from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from hotel_ml.classification.mlp_models import (
    HybridTabMXGBClassifier,
    TabularMLPClassifier,
    build_mlp_preprocessor,
)
from hotel_ml.preprocessing import make_linear_prep, make_tree_prep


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


def build_mlp() -> Pipeline:
    return Pipeline(
        [
            ("prep", make_linear_prep(include_year=False, min_agent_freq=25)),
            (
                "model",
                MLPClassifier(
                    hidden_layer_sizes=(128,),
                    activation="relu",
                    alpha=0.5,
                    learning_rate_init=5e-4,
                    batch_size=128,
                    max_iter=60,
                    early_stopping=True,
                    random_state=42,
                ),
            ),
        ]
    )


def build_tabm() -> Pipeline:
    return Pipeline([("prep", build_mlp_preprocessor()), ("model", TabularMLPClassifier(device="auto", random_state=42))])


def build_hybrid_tabm_xgb() -> Pipeline:
    return Pipeline([("model", HybridTabMXGBClassifier(device="auto", random_state=42))])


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


def build_logreg() -> Pipeline:
    return Pipeline(
        [
            ("prep", make_linear_prep(include_year=False, min_agent_freq=25)),
            ("model", LogisticRegression(C=10.0, max_iter=1000, random_state=42)),
        ]
    )


def build_knn() -> Pipeline:
    return Pipeline(
        [
            (
                "prep",
                make_linear_prep(include_year=False, min_agent_freq=50),
            ),
            ("model", KNeighborsClassifier(n_neighbors=101, weights="distance", metric="manhattan", n_jobs=-1)),
        ]
    )


def build_classification_model(model_id: str, *, scale_pos_weight: float = 1.41) -> Pipeline:
    if model_id == "xgboost_balanced":
        return build_xgboost(scale_pos_weight)
    if model_id == "xgboost_calibrated":
        return build_xgboost(1.0)
    builders = {
        "random_forest": build_random_forest,
        "mlp": build_mlp,
        "mlp_tabm": build_tabm,
        "hybrid_tabm_xgb": build_hybrid_tabm_xgb,
        "bagging": build_bagging,
        "logreg": build_logreg,
        "knn": build_knn,
    }
    if model_id not in builders:
        raise KeyError(f"Unknown classification model_id: {model_id}")
    return builders[model_id]()
