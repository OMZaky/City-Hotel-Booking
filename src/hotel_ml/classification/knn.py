"""KNN (notebooks/classification/knn.ipynb).

Run: python -m hotel_ml.classification.knn
"""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

# train_and_save: trains on final_train, scores on test, saves the model and its scores
# (this shared function uses the team's split files; the notebook uses its own random group split)
from hotel_ml.classification import train_and_save

# make_linear_prep: the team's shared preprocessing for distance-based models
# (fill empty numbers, scale every number column, one-hot the text columns)
from hotel_ml.preprocessing import make_linear_prep


def build_knn():
    # best grid-search settings from the notebook (random group split, scored by validation AUC)
    return Pipeline([
        # step 1: prepare the data. KNN measures distances, so every number column must be scaled,
        # otherwise a big column like LeadTime (0-600) would outweigh a small one like Adults (1-4)
        ("prep", make_linear_prep(
            include_year=False,     # no ArrivalDateYear: a new booking comes from a year the model never saw
            min_agent_freq=50,      # agents with fewer than 50 bookings are merged into one "other" agent
        )),
        # step 2: the model
        ("model", KNeighborsClassifier(
            n_neighbors=101,        # look at the 101 closest bookings (k)
            weights="uniform",      # all 101 neighbors get the same vote
            metric="manhattan",     # distance = sum of the differences of every column (p=1 in the notebook)
            n_jobs=-1,              # use all CPU cores
        )),
    ])


# runs only when this file is started directly (not when it is imported)
if __name__ == "__main__":
    train_and_save("knn", build_knn())
