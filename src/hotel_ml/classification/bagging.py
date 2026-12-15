"""Bagged decision trees (notebooks/classification/Bagging.ipynb).

Run: python -m hotel_ml.classification.bagging
"""

from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier

from hotel_ml.classification import make_pipeline, train_and_save


def build():
    # best grid-search params from the notebook
    return make_pipeline(BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=42),
        n_estimators=100, max_samples=0.5, max_features=1.0,
        n_jobs=-1, random_state=42,
    ))


if __name__ == "__main__":
    train_and_save("bagging", build())
