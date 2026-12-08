from __future__ import annotations

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from hotel_ml.preprocessing import make_linear_prep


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
