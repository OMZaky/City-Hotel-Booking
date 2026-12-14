import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from hotel_ml.data import assert_no_forbidden_columns

NUMERIC_BASE_COLUMNS = (
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "HasCompany",
)

CATEGORICAL_BASE_COLUMNS = (
    "ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "Agent", "CustomerType",
)


class BookingFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        include_arrival_year=True,
        add_cyclical_calendar=True,
        add_stay_guest_ratios=True,
        drop_raw_date=True,
    ):
        self.include_arrival_year = include_arrival_year
        self.add_cyclical_calendar = add_cyclical_calendar
        self.add_stay_guest_ratios = add_stay_guest_ratios
        self.drop_raw_date = drop_raw_date

    def fit(self, X, y=None):
        assert_no_forbidden_columns(X.columns, allow_targets=False)
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X):
        assert_no_forbidden_columns(X.columns, allow_targets=False)
        out = X.copy()
        for col in CATEGORICAL_BASE_COLUMNS:
            if col in out.columns:
                out[col] = out[col].astype(str).str.strip()

        arrival_dt = pd.to_datetime(out["ArrivalDate"])
        if self.add_cyclical_calendar:
            month_num = arrival_dt.dt.month.astype(float)
            week_num = out["ArrivalDateWeekNumber"].astype(float)
            out["MonthSin"] = np.sin(2.0 * np.pi * month_num / 12.0)
            out["MonthCos"] = np.cos(2.0 * np.pi * month_num / 12.0)
            out["WeekSin"] = np.sin(2.0 * np.pi * week_num / 53.0)
            out["WeekCos"] = np.cos(2.0 * np.pi * week_num / 53.0)
            out["ArrivalDayOfWeek"] = arrival_dt.dt.dayofweek.astype(int)

        if self.add_stay_guest_ratios:
            weekend = out["StaysInWeekendNights"].astype(float)
            weekday = out["StaysInWeekNights"].astype(float)
            total_nights = weekday + weekend
            children = out["Children"].fillna(0.0).astype(float)
            babies = out["Babies"].astype(float)
            out["TotalNights"] = total_nights
            out["WeekendShare"] = weekend / np.maximum(total_nights, 1.0)
            out["TotalGuests"] = out["Adults"].astype(float) + children + babies
            out["HasKids"] = ((children + babies) > 0).astype(int)
            out["HasAgent"] = out["Agent"].ne("no agent").astype(int)

        if not self.include_arrival_year and "ArrivalDateYear" in out.columns:
            out = out.drop(columns=["ArrivalDateYear"])
        if self.drop_raw_date and "ArrivalDate" in out.columns:
            out = out.drop(columns=["ArrivalDate"])
        return out

    def get_output_column_groups(self):
        num_cols = list(NUMERIC_BASE_COLUMNS)
        if not self.include_arrival_year:
            num_cols.remove("ArrivalDateYear")
        if self.add_cyclical_calendar:
            num_cols.extend(["MonthSin", "MonthCos", "WeekSin", "WeekCos", "ArrivalDayOfWeek"])
        if self.add_stay_guest_ratios:
            num_cols.extend(["TotalNights", "WeekendShare", "TotalGuests", "HasKids", "HasAgent"])
        return num_cols, list(CATEGORICAL_BASE_COLUMNS)
