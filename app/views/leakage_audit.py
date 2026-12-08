"""Selected champion models and booking-time leakage audit page."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd
import streamlit as st

from hotel_ml.data import APPROVED_INPUT_COLUMNS, FORBIDDEN_COLUMNS

st.caption(
    "Summary of final deployed champion models alongside the strict booking-time feature contract "
    "and excluded post-booking leakage columns."
)

APPROVED_GROUPS: dict[str, str] = {
    "LeadTime": "Booking timing",
    "ArrivalDateYear": "Arrival calendar",
    "ArrivalDateMonth": "Arrival calendar",
    "ArrivalDateWeekNumber": "Arrival calendar",
    "ArrivalDateDayOfMonth": "Arrival calendar",
    "ArrivalDate": "Arrival calendar",
    "StaysInWeekendNights": "Stay length",
    "StaysInWeekNights": "Stay length",
    "Adults": "Party size",
    "Children": "Party size",
    "Babies": "Party size",
    "Meal": "Product and channel",
    "MarketSegment": "Product and channel",
    "DistributionChannel": "Product and channel",
    "ReservedRoomType": "Product and channel",
    "Agent": "Product and channel",
    "CustomerType": "Product and channel",
    "HasCompany": "Product and channel",
}

FORBIDDEN_REASONS: dict[str, str] = {
    "ReservationStatus": "Direct target leak (Canceled / Check-Out outcome)",
    "ReservationStatusDate": "Post-booking outcome or check-out timestamp",
    "DepositType": "Often set or updated after booking confirmation",
    "AssignedRoomType": "Assigned at check-in rather than at reservation time",
    "BookingChanges": "Post-booking modification counter",
    "DaysInWaitingList": "Post-booking queue duration",
    "RequiredCarParkingSpaces": "Typically captured at or near arrival",
    "TotalOfSpecialRequests": "Accumulated after initial reservation creation",
    "PreviousCancellations": "Guest history not available for first-time quotes",
    "PreviousBookingsNotCanceled": "Guest history not available for first-time quotes",
    "IsRepeatedGuest": "Account-history status unavailable at anonymous quote time",
    "Country": "Omitted to prevent nationality bias and post-booking ID enrichment",
}

@dataclass(frozen=True)
class ChampionCard:
    task: str
    badge: str
    color: Literal["green", "blue"]
    model: str
    highlights: tuple[str, ...]
    rationale: str


CHAMPIONS: tuple[ChampionCard, ...] = (
    ChampionCard(
        task="Regression (ADR)",
        badge="Deployed champion",
        color="green",
        model="Hybrid Ridge (alpha=200) + XGBoost",
        highlights=(
            "Test R2: 0.7481",
            "RMSE: €20.90 | MAE: €15.30",
            "WAPE: 12.71%",
        ),
        rationale="Combines Ridge linear multi-year inflation trend with XGBoost residual adjustments.",
    ),
    ChampionCard(
        task="Classification (IsCanceled)",
        badge="Deployed champion",
        color="green",
        model="XGBoost Run 2 (Balanced + Calibrated)",
        highlights=(
            "Test ROC-AUC: 0.7728 | PR-AUC: 0.6941",
            "Balanced accuracy: 70.05% | Top-10% lift: 2.35x",
            "Calibrated variant ECE: 0.0310",
        ),
        rationale="Strong chronological ranking and balanced recall without Year leakage.",
    ),
    ChampionCard(
        task="Clustering (Segments)",
        badge="Dual champions",
        color="blue",
        model="K-Means (k=6) + GMM (k=3, tied)",
        highlights=(
            "PCA 90% (9 components): Sil 0.2076 / 0.2087",
            "ADR spread: €68.87 across K-Means segments",
            "Cancel spread: 39.21 pp across GMM macro groups",
        ),
        rationale="Separates high-risk advance groups from stable corporate bookings unsupervised.",
    ),
)

cols = st.columns(3)
for col, item in zip(cols, CHAMPIONS, strict=True):
    with col.container(border=True, height="stretch"):
        st.badge(item.badge, icon=":material/verified:", color=item.color)
        st.subheader(item.task)
        st.markdown(f"**{item.model}**")
        st.markdown("\n".join(f"- {h}" for h in item.highlights))
        st.caption(item.rationale)

st.space("small")

with st.container(border=True):
    st.subheader("Booking-time leakage audit", icon=":material/shield:")
    st.caption(
        "Predictions rely exclusively on fields available when a booking is created; "
        "post-booking confirmation, deposit, and stay outcome columns are blocked at schema validation."
    )

    approved_df = pd.DataFrame(
        [
            {"Column": col, "Feature group": APPROVED_GROUPS.get(col, "Booking attribute")}
            for col in APPROVED_INPUT_COLUMNS
        ]
    )
    forbidden_df = pd.DataFrame(
        [
            {"Column": col, "Why excluded": FORBIDDEN_REASONS.get(col, "Post-booking leakage field")}
            for col in FORBIDDEN_COLUMNS
        ]
    )

    c_app, c_forb = st.columns(2)
    with c_app:
        st.markdown(f"**Approved booking-time inputs ({len(approved_df)})**")
        st.dataframe(
            approved_df,
            hide_index=True,
            alt="List of all 18 approved booking-time input columns and their feature groups",
            column_config={
                "Column": st.column_config.TextColumn("Column", pinned=True),
                "Feature group": "Feature group",
            },
        )
    with c_forb:
        st.markdown(f"**Excluded post-booking / leakage columns ({len(forbidden_df)})**")
        st.dataframe(
            forbidden_df,
            hide_index=True,
            alt="List of all 12 excluded post-booking leakage columns and why each is blocked",
            column_config={
                "Column": st.column_config.TextColumn("Column", pinned=True),
                "Why excluded": st.column_config.TextColumn("Why excluded", width="large"),
            },
        )

    st.markdown(
        "**Verified integrity guards**\n"
        "- Zero chronological overlap between `final_train` (through 2016-12-29) and `test` (2017-01-01 onward).\n"
        "- Rare `Agent` frequency grouping (`min_frequency`) is fit inside each sklearn pipeline on training folds only.\n"
        "- The single extreme `ADR = 5400` training outlier is capped inside training preprocessing, leaving test evaluation untouched.\n"
        "- Sparse `Children` and `Babies` counts (`0.46%`) are collapsed into binary `HasKids` only inside unsupervised clustering distances."
    )
