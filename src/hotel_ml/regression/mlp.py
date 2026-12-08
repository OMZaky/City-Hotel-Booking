from __future__ import annotations

from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

from hotel_ml.preprocessing import NonNegativeRegressor, make_linear_prep


def build_mlp() -> Pipeline:
    return Pipeline(
        [
            ("prep", make_linear_prep(include_year=False, min_agent_freq=100)),
            (
                "model",
                NonNegativeRegressor(
                    MLPRegressor(
                        hidden_layer_sizes=(128,),
                        activation="relu",
                        alpha=50.0,
                        batch_size=512,
                        learning_rate_init=0.005,
                        max_iter=150,
                        tol=1e-3,
                        early_stopping=True,
                        random_state=42,
                    ),
                    min_value=0.0,
                ),
            ),
        ]
    )
