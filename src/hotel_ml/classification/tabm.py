from __future__ import annotations

from sklearn.pipeline import Pipeline

from hotel_ml.classification.mlp_models import (
    TabularMLPClassifier,
    build_mlp_preprocessor,
)


def build_tabm() -> Pipeline:
    return Pipeline([("prep", build_mlp_preprocessor()), ("model", TabularMLPClassifier(device="auto", random_state=42))])
