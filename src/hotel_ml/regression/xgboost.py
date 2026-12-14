from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from hotel_ml.preprocessing import NonNegativeRegressor, make_tree_prep


def build_xgboost():
    xgb = XGBRegressor(
        n_estimators=1000,
        learning_rate=0.1,
        max_depth=6,
        reg_alpha=10.0,
        reg_lambda=5.0,
        tree_method="hist",
        device="cpu",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline([
        ("prep", make_tree_prep(include_month=False, add_cyclical=True, add_ratios=True, min_agent_freq=50)),
        ("model", NonNegativeRegressor(xgb, min_value=0.0)),
    ])
