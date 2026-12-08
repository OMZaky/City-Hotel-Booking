from __future__ import annotations

from sklearn.pipeline import Pipeline

from hotel_ml.classification.mlp_models import HybridTabMXGBClassifier


def build_hybrid_tabm_xgb() -> Pipeline:
    return Pipeline([("model", HybridTabMXGBClassifier(device="auto", random_state=42))])
