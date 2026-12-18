"""XGBoost (XGBrgressor.ipynb).

Features: the notebook's USED_GROUPS (best-first feature selection).
Tuned with GridSearchCV (CV R2 0.762); tree_method and random_state as in mk().
"""
from xgboost import XGBRegressor

from hotel_ml.adr_v2 import RANDOM_STATE

FEATURES = ["ReservedRoomType", "ArrivalWeekNumber", "MarketSegment", "LeadTime", "ArrivalYear",
            "Meal", "Adults", "Children", "CustomerType", "Agent(top15)"]


def build():
    return XGBRegressor(
        n_estimators=1000,
        learning_rate=0.03,
        max_depth=9,
        min_child_weight=1,
        subsample=0.85,
        colsample_bytree=1.0,
        reg_lambda=1,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


if __name__ == "__main__":
    from hotel_ml.adr_v2 import train_and_save
    _, metrics = train_and_save("xgboost", FEATURES, build())
    print(metrics)
