"""Linear Regression (Linear_regression.ipynb).

Features: the notebook's USED_GROUPS (best-first feature selection).
Tuned with GridSearchCV: StandardScaler on numeric columns, fit_intercept=True,
positive=False (CV R2 0.604).
"""
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["ReservedRoomType", "ArrivalMonth", "MarketSegment", "ArrivalYear",
            "Meal", "LeadTime", "DepositType", "Adults", "Children"]

# numeric columns get scaled, the one-hot columns pass through unchanged
NUMERIC = ["ArrivalDateYear", "LeadTime", "Adults", "Children"]


def build():
    scale = ColumnTransformer([("scale", StandardScaler(), NUMERIC)], remainder="passthrough")
    return make_pipeline(scale, LinearRegression(fit_intercept=True, positive=False))


if __name__ == "__main__":
    from hotel_ml.adr_v2 import train_and_save
    _, metrics = train_and_save("linear", FEATURES, build())
    print(metrics)
