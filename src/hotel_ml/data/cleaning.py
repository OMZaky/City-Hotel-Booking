"""Deterministic pre-split cleaning for City Hotel (H2.csv).

Matches `notebooks/preprocessing.ipynb` and `reports/milestone1/data_quality_audit.md`
row-for-row without learning any population statistics before splitting.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

APPROVED_INPUT_COLUMNS: tuple[str, ...] = (
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateMonth",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "ArrivalDate",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "Meal",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "Agent",
    "CustomerType",
    "HasCompany",
)

TARGET_COLUMNS: tuple[str, ...] = ("ADR", "IsCanceled")

FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "ReservationStatus",
        "ReservationStatusDate",
        "Country",
        "AssignedRoomType",
        "BookingChanges",
        "DepositType",
        "DaysInWaitingList",
        "IsRepeatedGuest",
        "PreviousCancellations",
        "PreviousBookingsNotCanceled",
        "RequiredCarParkingSpaces",
        "TotalOfSpecialRequests",
    }
)

NUMERICAL_CLEAN_COLUMNS: tuple[str, ...] = (
    "IsCanceled",
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "BookingChanges",
    "DaysInWaitingList",
    "ADR",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
    "HasCompany",
)

STATUS_TO_CANCELED: dict[str, int] = {
    "Check-Out": 0,
    "Canceled": 1,
    "No-Show": 1,
}


@dataclass(frozen=True)
class TemporalMetadata:
    """Split-only calendar metadata; NEVER passed as predictive features."""

    booking_dates: pd.Series
    planned_departure_dates: pd.Series
    outcome_dates: pd.Series


def clean_raw_h2(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict[str, int]]:
    """Apply fixed deterministic parsing, scope filtering, and outcome stripping.

    Parameters
    ----------
    raw_df:
        Raw `data/raw/H2.csv` read with `dtype="string", keep_default_na=False`.

    Returns
    -------
    cleaned_df:
        78,676 x 30 cleaned table (without `ReservationStatus` / `ReservationStatusDate`,
        with `HasCompany` and datetime `ArrivalDate`).
    reservation_status_dates:
        Temporary datetime series aligned to `cleaned_df` for conservative outcome
        availability checks during splitting.
    audit_counts:
        Row counts at each deterministic cleaning step.
    """
    df = raw_df.copy()
    audit: dict[str, int] = {"raw_rows": len(df)}

    for col in df.select_dtypes(include=["string", "object"]).columns:
        df[col] = df[col].astype("string").str.strip()

    df["Children"] = df["Children"].replace("NA", pd.NA)
    df["Country"] = df["Country"].replace("NULL", "unknown")
    df["Agent"] = df["Agent"].replace("NULL", "no agent")
    df["HasCompany"] = df["Company"].ne("NULL").astype("int64")
    df = df.drop(columns=["Company"])

    for col in NUMERICAL_CLEAN_COLUMNS:
        numeric_series = pd.to_numeric(df[col])
        if col == "ADR" or numeric_series.isna().any():
            df[col] = numeric_series.astype("float64")
        else:
            df[col] = numeric_series.astype("int64")

    # Study scope: overnight bookings with >= 1 adult
    mask_adults = df["Adults"] > 0
    audit["removed_no_adults"] = int((~mask_adults).sum())
    df = df.loc[mask_adults]

    mask_nights = (df["StaysInWeekNights"] + df["StaysInWeekendNights"]) > 0
    audit["removed_no_nights"] = int((~mask_nights).sum())
    df = df.loc[mask_nights]

    # Historical label-quality validation checks
    mask_adr = df["ADR"] >= 0
    audit["removed_negative_adr"] = int((~mask_adr).sum())
    df = df.loc[mask_adr]

    mapped_status = df["ReservationStatus"].map(STATUS_TO_CANCELED)
    mask_status = df["IsCanceled"].eq(mapped_status)
    audit["removed_status_conflict"] = int((~mask_status).sum())
    df = df.loc[mask_status].reset_index(drop=True)

    audit["cleaned_rows"] = len(df)
    audit["total_removed"] = audit["raw_rows"] - audit["cleaned_rows"]

    reservation_status_dates = pd.to_datetime(df["ReservationStatusDate"])
    df = df.drop(columns=["ReservationStatus", "ReservationStatusDate"])

    df["ArrivalDate"] = pd.to_datetime(
        df["ArrivalDateYear"].astype("string")
        + "-"
        + df["ArrivalDateMonth"].astype("string")
        + "-"
        + df["ArrivalDateDayOfMonth"].astype("string"),
        format="%Y-%B-%d",
    )

    return df, reservation_status_dates, audit


def compute_temporal_metadata(
    cleaned_df: pd.DataFrame,
    reservation_status_dates: pd.Series,
) -> TemporalMetadata:
    """Compute booking-entry and conservative outcome-availability dates."""
    arrival = pd.to_datetime(cleaned_df["ArrivalDate"])
    booking_dates = arrival - pd.to_timedelta(cleaned_df["LeadTime"], unit="D")
    total_nights = cleaned_df["StaysInWeekNights"] + cleaned_df["StaysInWeekendNights"]
    planned_departure_dates = arrival + pd.to_timedelta(total_nights, unit="D")
    outcome_dates = pd.concat(
        [pd.to_datetime(reservation_status_dates), planned_departure_dates], axis=1
    ).max(axis=1)
    return TemporalMetadata(
        booking_dates=booking_dates,
        planned_departure_dates=planned_departure_dates,
        outcome_dates=outcome_dates,
    )
