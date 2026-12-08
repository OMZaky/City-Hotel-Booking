"""Selected champion models and booking-time leakage audit page."""

from __future__ import annotations

from typing import Literal

import pandas as pd
import streamlit as st

from hotel_ml.data import APPROVED_INPUT_COLUMNS, FORBIDDEN_COLUMNS
from hotel_ml.inference import artifact_status
from hotel_ml.registry import get_champion, get_model_metrics, get_models

st.caption(
    "Summary of champion models configured in `MODEL_REGISTRY` alongside the strict booking-time "
    "feature contract and excluded post-booking leakage columns."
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

TASK_HEADERS = {
    "regression": "Regression (ADR)",
    "classification": "Classification (IsCanceled)",
    "clustering": "Clustering (Segments)",
}


def _highlights(task: str, metrics: dict[str, float]) -> list[str]:
    lines: list[str] = []
    if task == "regression":
        if "r2" in metrics:
            lines.append(f"Test R2: {metrics['r2']:.4f}")
        if "rmse" in metrics and "mae" in metrics:
            lines.append(f"RMSE: €{metrics['rmse']:.2f} | MAE: €{metrics['mae']:.2f}")
    elif task == "classification":
        if "roc_auc" in metrics:
            pr = f" | PR-AUC: {metrics['pr_auc']:.4f}" if "pr_auc" in metrics else ""
            lines.append(f"Test ROC-AUC: {metrics['roc_auc']:.4f}{pr}")
        if "balanced_accuracy" in metrics and "f1" in metrics:
            lines.append(f"BalAcc: {metrics['balanced_accuracy']:.2%} | F1: {metrics['f1']:.4f}")
    else:
        if "silhouette" in metrics:
            k_txt = f"k={int(metrics['n_clusters'])} | " if "n_clusters" in metrics else ""
            lines.append(f"{k_txt}Silhouette: {metrics['silhouette']:.4f}")
        if "adr_spread_eur" in metrics:
            lines.append(f"ADR spread: €{metrics['adr_spread_eur']:.2f}")
        if "cancel_spread_pp" in metrics:
            lines.append(f"Cancel spread: {metrics['cancel_spread_pp']:.2f} pp")
    return lines or ["Metrics recorded after training"]


status_map = {(r["task"], r["model_id"]): r["exists"] for r in artifact_status()}
cols = st.columns(3)
for col, task in zip(cols, ("regression", "classification", "clustering"), strict=True):
    spec = get_champion(task)
    metrics = get_model_metrics(task, spec.model_id)
    ready = status_map.get((task, spec.model_id), False)
    badge_color: Literal["green", "blue"] = "green" if ready else "blue"
    bullets = [*_highlights(task, metrics), f"Registered models: {len(get_models(task))}"]
    with col.container(border=True, height="stretch"):
        st.badge("Ready champion" if ready else "Artifact missing", icon=":material/verified:", color=badge_color)
        st.subheader(TASK_HEADERS[task])
        st.markdown(f"**{spec.display_name}**")
        st.markdown("\n".join(f"- {b}" for b in bullets))
        st.caption(spec.description)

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
