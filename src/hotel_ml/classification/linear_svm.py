from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from hotel_ml.classification import train_and_save
from hotel_ml.preprocessing import make_linear_prep


def build_linear_svm(C=10.0, class_weight="balanced"):
    base_svm = LinearSVC(
        C=C,
        class_weight=class_weight,
        max_iter=3000,
        random_state=42,
    )
    return Pipeline([
        ("prep", make_linear_prep(include_year=False, min_agent_freq=50)),
        ("model", CalibratedClassifierCV(estimator=base_svm, method="sigmoid", cv=5)),
    ])


if __name__ == "__main__":
    train_and_save("linear_svm", build_linear_svm())
