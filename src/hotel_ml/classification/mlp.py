"""Multi-layer perceptron (notebooks/classification/MLP.ipynb).

Run: python -m hotel_ml.classification.mlp
"""

from sklearn.neural_network import MLPClassifier

from hotel_ml.classification import make_pipeline, train_and_save


def build():
    # best grid-search params from the notebook
    return make_pipeline(MLPClassifier(
        hidden_layer_sizes=(128, 64), alpha=1e-4, learning_rate_init=1e-2,
        max_iter=200, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
        random_state=42,
    ))


if __name__ == "__main__":
    train_and_save("mlp", build())
