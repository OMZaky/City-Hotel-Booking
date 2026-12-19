from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from hotel_ml.classification import train_and_save
from hotel_ml.preprocessing import make_linear_prep


def build_knn():
    # tuned knn params from notebook
    return Pipeline([
        ("prep", make_linear_prep(
            include_year=False,
            min_agent_freq=50,
        )),
        ("model", KNeighborsClassifier(
            n_neighbors=101,
            weights="distance",
            metric="manhattan",
            n_jobs=-1,
        )),
    ])


if __name__ == "__main__":
    train_and_save("knn", build_knn())
