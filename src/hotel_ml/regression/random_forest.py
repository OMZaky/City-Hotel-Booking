from sklearn.ensemble import RandomForestRegressor

FEATURES = [
    "ReservedRoomType", "ArrivalWeekNumber", "LeadTime", "ArrivalYear",
    "Meal", "MarketSegment", "Adults", "StaysWeekendNights", "Agent(top15)",
]


def build_random_forest():
    return RandomForestRegressor(
        n_estimators=400,
        max_depth=30,
        max_features=0.7,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )
