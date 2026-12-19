"""XGBoost (notebooks/classification/xgboost.ipynb).

Run: python -m hotel_ml.classification.xgboost
"""

from xgboost import XGBClassifier

# make_pipeline: the team's shared preprocessing (fill empty numbers, one-hot the text columns, scale)
# train_and_save: trains on final_train, scores on test, saves the model and its scores
# (this shared function uses the team's split files; the notebook uses its own random group split)
from hotel_ml.classification import make_pipeline, train_and_save


def build_xgboost():
    # best random-search params from the notebook (random group split), n_estimators picked by early stopping
    # (the notebook also trains on one row per block of identical rows; this shared pipeline uses all rows)
    return make_pipeline(XGBClassifier(
        n_estimators=100,       # number of trees (from notebook random search)
        learning_rate=0.2,      # how much each new tree corrects (bigger = faster, fewer trees needed)
        max_depth=8,            # how deep a tree can grow
        min_child_weight=5,     # a leaf needs at least this much data
        subsample=1.0,          # each tree sees all the rows
        colsample_bytree=0.8,   # each tree sees 80% of the columns (picked at random)
        gamma=0,                # no minimum loss improvement needed for a split
        reg_lambda=10,          # penalty on big leaf values
        scale_pos_weight=3,     # a canceled row counts 3 times as much as a non-canceled one
        random_state=42,        # same result every run
        n_jobs=-1,              # use all CPU cores
    ))


# runs only when this file is started directly (not when it is imported)
if __name__ == "__main__":
    train_and_save("xgboost_balanced", build_xgboost())
