"""Random forest (notebooks/classification/RandomForest.ipynb).

Run: python -m hotel_ml.classification.random_forest
"""

from sklearn.ensemble import RandomForestClassifier

from hotel_ml.classification import make_pipeline, train_and_save


def build():
    # best grid-search params from the notebook (chosen by cross-validated ROC-AUC)
    return make_pipeline(RandomForestClassifier(
        n_estimators=200, max_depth=20, max_features=0.5,
        n_jobs=-1, random_state=42,
    ))


if __name__ == "__main__":
    train_and_save("random_forest", build())
