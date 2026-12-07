"""Booking-time input schema constructor matching the exact 18-column H2 contract."""

from __future__ import annotations

import datetime as dt

import pandas as pd

from hotel_ml.data.cleaning import APPROVED_INPUT_COLUMNS

MONTH_NAMES: tuple[str, ...] = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


def build_booking_row(
    *,
    lead_time: int,
    arrival_date: str | dt.date | pd.Timestamp,
    stays_in_weekend_nights: int,
    stays_in_week_nights: int,
    adults: int,
    children: float = 0.0,
    babies: int = 0,
    meal: str = "BB",
    market_segment: str = "Online TA",
    distribution_channel: str = "TA/TO",
    reserved_room_type: str = "A",
    agent: str = "9",
    customer_type: str = "Transient",
    has_company: int = 0,
) -> pd.DataFrame:
    """Build a validated single-row DataFrame matching `APPROVED_INPUT_COLUMNS`.

    Derives `ArrivalDateYear`, `ArrivalDateMonth`, `ArrivalDateWeekNumber`, and
    `ArrivalDateDayOfMonth` consistently from `arrival_date`.
    """
    if adults < 1:
        raise ValueError("Adults must be >= 1 to match the study scope.")
    if (stays_in_weekend_nights + stays_in_week_nights) < 1:
        raise ValueError("Total reserved nights must be >= 1 to match the study scope.")
    if lead_time < 0:
        raise ValueError("LeadTime must be >= 0.")

    ts = pd.Timestamp(arrival_date)
    row = {
        "LeadTime": int(lead_time),
        "ArrivalDateYear": int(ts.year),
        "ArrivalDateMonth": MONTH_NAMES[ts.month - 1],
        "ArrivalDateWeekNumber": int(ts.isocalendar().week),
        "ArrivalDateDayOfMonth": int(ts.day),
        "ArrivalDate": ts,
        "StaysInWeekendNights": int(stays_in_weekend_nights),
        "StaysInWeekNights": int(stays_in_week_nights),
        "Adults": int(adults),
        "Children": float(children) if pd.notna(children) else float("nan"),
        "Babies": int(babies),
        "Meal": str(meal).strip(),
        "MarketSegment": str(market_segment).strip(),
        "DistributionChannel": str(distribution_channel).strip(),
        "ReservedRoomType": str(reserved_room_type).strip(),
        "Agent": str(agent).strip() or "no agent",
        "CustomerType": str(customer_type).strip(),
        "HasCompany": int(bool(has_company)),
    }
    return pd.DataFrame([row], columns=list(APPROVED_INPUT_COLUMNS))
