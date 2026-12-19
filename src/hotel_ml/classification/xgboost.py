from xgboost import XGBClassifier

from hotel_ml.classification import make_pipeline, train_and_save


def build_xgboost():
    # tuned params from notebook
    return make_pipeline(XGBClassifier(
        n_estimators=100,
        learning_rate=0.2,
        max_depth=8,
        min_child_weight=5,
        subsample=1.0,
        colsample_bytree=0.8,
        gamma=0,
        reg_lambda=10,
        scale_pos_weight=3,
        random_state=42,
        n_jobs=-1,
    ))


if __name__ == "__main__":
    train_and_save("xgboost_balanced", build_xgboost())
