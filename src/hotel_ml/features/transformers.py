"""Leakage-free, picklable booking-time feature engineering for H2."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from hotel_ml.data.splits import assert_no_forbidden_columns

NUMERIC_BASE_COLUMNS: tuple[str, ...] = (
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "HasCompany",
)

CATEGORICAL_BASE_COLUMNS: tuple[str, ...] = (
    "ArrivalDateMonth",
    "Meal",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "Agent",
    "CustomerType",
)


class BookingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless booking-time feature engineering safe for sklearn Pipelines & joblib.

    Learns zero population parameters in `fit()`, enforces zero forbidden columns,
    and outputs a clean numeric + categorical DataFrame ready for `ColumnTransformer`.
    """

    def __init__(
        self,
        *,
        include_arrival_year: bool = True,
        add_cyclical_calendar: bool = True,
        add_stay_guest_ratios: bool = True,
        drop_raw_date: bool = True,
    ) -> None:
        self.include_arrival_year = include_arrival_year
        self.add_cyclical_calendar = add_cyclical_calendar
        self.add_stay_guest_ratios = add_stay_guest_ratios
        self.drop_raw_date = drop_raw_date

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "BookingFeatureEngineer":
        assert_no_forbidden_columns(X.columns, allow_targets=False)
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        assert_no_forbidden_columns(X.columns, allow_targets=False)
        out = X.copy()

        # Normalize string columns cleanly for both batch splits and single-row inference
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
            total_nights = (
                out["StaysInWeekNights"].astype(float)
                + out["StaysInWeekendNights"].astype(float)
            )
            safe_nights = np.maximum(total_nights, 1.0)
            children_filled = out["Children"].fillna(0.0).astype(float)
            total_guests = (
                out["Adults"].astype(float) + children_filled + out["Babies"].astype(float)
            )
            out["TotalNights"] = total_nights
            out["WeekendShare"] = out["StaysInWeekendNights"].astype(float) / safe_nights
            out["TotalGuests"] = total_guests
            out["HasKids"] = ((children_filled + out["Babies"].astype(float)) > 0).astype(int)
            out["HasAgent"] = out["Agent"].ne("no agent").astype(int)

        if not self.include_arrival_year and "ArrivalDateYear" in out.columns:
            out = out.drop(columns=["ArrivalDateYear"])

        if self.drop_raw_date and "ArrivalDate" in out.columns:
            out = out.drop(columns=["ArrivalDate"])

        return out

    def get_output_column_groups(self) -> tuple[list[str], list[str]]:
        """Return (numeric_columns, categorical_columns) emitted by `transform()`."""
        num_cols = list(NUMERIC_BASE_COLUMNS)
        if not self.include_arrival_year:
            num_cols.remove("ArrivalDateYear")

        if self.add_cyclical_calendar:
            num_cols.extend(
                ["MonthSin", "MonthCos", "WeekSin", "WeekCos", "ArrivalDayOfWeek"]
            )
        if self.add_stay_guest_ratios:
            num_cols.extend(
                ["TotalNights", "WeekendShare", "TotalGuests", "HasKids", "HasAgent"]
            )

        cat_cols = list(CATEGORICAL_BASE_COLUMNS)
        return num_cols, cat_cols
