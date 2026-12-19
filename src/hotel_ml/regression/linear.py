from sklearn.linear_model import LinearRegression

FEATURES = [
    "ReservedRoomType", "ArrivalMonth", "MarketSegment", "ArrivalYear",
    "Meal", "LeadTime", "DepositType", "Adults", "Agent(top15)",
]


def build_linear():
    return LinearRegression(fit_intercept=True, positive=False)
