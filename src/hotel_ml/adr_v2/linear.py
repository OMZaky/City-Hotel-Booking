"""Linear Regression (Linear_regression.ipynb).

Features: the notebook's USED_GROUPS (best-first feature selection).
Tuned with GridSearchCV: no scaling (passthrough), fit_intercept=True, positive=False.
"""
from sklearn.linear_model import LinearRegression

FEATURES = ["ReservedRoomType", "ArrivalMonth", "MarketSegment", "ArrivalYear",
            "Meal", "LeadTime", "DepositType", "Adults", "Agent(top15)"]


def build():
    return LinearRegression(fit_intercept=True, positive=False)


if __name__ == "__main__":
    from hotel_ml.adr_v2 import train_and_save
    _, metrics = train_and_save("linear", FEATURES, build())
    print(metrics)
