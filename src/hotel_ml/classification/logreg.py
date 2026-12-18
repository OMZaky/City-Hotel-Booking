"""Logistic regression (notebooks/classification/LogReg.ipynb).

Run: python -m hotel_ml.classification.logreg
"""

from sklearn.linear_model import LogisticRegression

from hotel_ml.classification import make_pipeline, train_and_save


def build():
    # best grid-search params from the notebook (chosen by cross-validated ROC-AUC): C=10, L2 penalty (l1_ratio=0)
    return make_pipeline(LogisticRegression(C=10.0, l1_ratio=0.0, max_iter=1000, random_state=42))


if __name__ == "__main__":
    train_and_save("logreg", build())
