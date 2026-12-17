"""Random Forest (Random forest.ipynb).

Features: the notebook's USED_GROUPS (best-first feature selection).
Tuned with GridSearchCV (CV R2 0.738).
"""
from sklearn.ensemble import RandomForestRegressor

from hotel_ml.adr_v2 import RANDOM_STATE

FEATURES = ["ReservedRoomType", "ArrivalWeekNumber", "LeadTime", "ArrivalYear",
            "Meal", "StaysWeekNights", "MarketSegment", "Adults", "StaysWeekendNights"]


def build():
    return RandomForestRegressor(
        n_estimators=600,
        max_depth=20,
        max_features=0.7,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


if __name__ == "__main__":
    from hotel_ml.adr_v2 import train_and_save
    _, metrics = train_and_save("random_forest", FEATURES, build())
    print(metrics)
