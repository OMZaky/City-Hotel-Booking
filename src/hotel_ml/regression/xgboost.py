from xgboost import XGBRegressor

FEATURES = [
    "ReservedRoomType", "ArrivalWeekNumber", "MarketSegment", "LeadTime", "ArrivalYear",
    "Meal", "Adults", "Children", "CustomerType", "Agent(top15)",
]


def build_xgboost():
    return XGBRegressor(
        n_estimators=1000,
        learning_rate=0.03,
        max_depth=9,
        min_child_weight=1,
        subsample=0.85,
        colsample_bytree=1.0,
        reg_lambda=1,
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )
