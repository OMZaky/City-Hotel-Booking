"""XGBoost (notebooks/classification/xgboost.ipynb).

Run: python -m hotel_ml.classification.xgboost
"""

from xgboost import XGBClassifier

# make_pipeline: the team's shared preprocessing (fill empty numbers, one-hot the text columns, scale)
# train_and_save: trains on final_train, scores on test, saves the model and its scores
from hotel_ml.classification import make_pipeline, train_and_save


def build_xgboost():
    # best random-search params from the notebook, n_estimators picked by early stopping
    return make_pipeline(XGBClassifier(
        n_estimators=134,       # number of trees (picked by early stopping)
        learning_rate=0.01,     # how much each new tree corrects (small = slow and careful)
        max_depth=5,            # how deep a tree can grow
        min_child_weight=1,     # a leaf needs at least this much data
        subsample=0.8,          # each tree sees 80% of the rows (picked at random)
        colsample_bytree=1.0,   # each tree sees all the columns
        gamma=0,                # no minimum improvement needed to split
        reg_lambda=1,           # penalty on big leaf values
        scale_pos_weight=3,     # a canceled row counts 3 times as much as a non-canceled one
        random_state=42,        # same result every run
        n_jobs=-1,              # use all CPU cores
    ))


# runs only when this file is started directly (not when it is imported)
if __name__ == "__main__":
    train_and_save("xgboost_balanced", build_xgboost())
