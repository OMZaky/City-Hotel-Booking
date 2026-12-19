from sklearn.linear_model import LogisticRegression

from hotel_ml.classification import make_pipeline, train_and_save


def build():
    # tuned params from notebook
    return make_pipeline(LogisticRegression(C=10.0, l1_ratio=0.0, max_iter=1000, random_state=42))


if __name__ == "__main__":
    train_and_save("logreg", build())
