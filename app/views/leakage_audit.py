"""Selected champion models and booking-time leakage audit page."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd
import streamlit as st

from hotel_ml.data import APPROVED_INPUT_COLUMNS, FORBIDDEN_COLUMNS
from hotel_ml.inference import all_artifact_status
from hotel_ml.registry import get_model_metrics, get_model_spec, load_gui_selection

st.caption(
    "Summary of your active champion models alongside the strict booking-time feature contract "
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

TASK_HEADERS = {
    "regression": "Regression (ADR)",
    "classification": "Classification (IsCanceled)",
    "clustering": "Clustering (Segments)",
}


@dataclass(frozen=True)
class ChampionCard:
    task_label: str
    badge: str
    color: Literal["green", "blue"]
    model: str
    highlights: tuple[str, ...]
    rationale: str


def _build_highlights(task: str, metrics: dict[str, float]) -> tuple[str, ...]:
    if task == "regression":
        parts = []
        if "r2" in metrics:
            parts.append(f"Test R2: {metrics['r2']:.4f}")
        if "rmse" in metrics and "mae" in metrics:
            parts.append(f"RMSE: €{metrics['rmse']:.2f} | MAE: €{metrics['mae']:.2f}")
        elif "rmse" in metrics:
            parts.append(f"RMSE: €{metrics['rmse']:.2f}")
        return tuple(parts) or ("Metrics recorded after training",)
    if task == "classification":
        parts = []
        if "roc_auc" in metrics:
            pr = f" | PR-AUC: {metrics['pr_auc']:.4f}" if "pr_auc" in metrics else ""
            parts.append(f"Test ROC-AUC: {metrics['roc_auc']:.4f}{pr}")
        if "balanced_accuracy" in metrics and "f1" in metrics:
            parts.append(f"BalAcc: {metrics['balanced_accuracy']:.2%} | F1: {metrics['f1']:.4f}")
        if "ece_10bin" in metrics:
            parts.append(f"ECE: {metrics['ece_10bin']:.4f}")
        return tuple(parts) or ("Metrics recorded after training",)

    parts = []
    if "silhouette" in metrics:
        k_txt = f"k={int(metrics['n_clusters'])}" if "n_clusters" in metrics else ""
        parts.append(f"{k_txt} | Silhouette: {metrics['silhouette']:.4f}".strip(" |"))
    if "adr_spread_eur" in metrics:
        parts.append(f"ADR spread: €{metrics['adr_spread_eur']:.2f}")
    if "cancel_spread_pp" in metrics:
        parts.append(f"Cancel spread: {metrics['cancel_spread_pp']:.2f} pp")
    return tuple(parts) or ("Metrics recorded after training",)


selection = load_gui_selection()
status_map = {(r["task"], r["model_id"]): r["exists"] for r in all_artifact_status()}

cards: list[ChampionCard] = []
for task in ("regression", "classification", "clustering"):
    champ_id = selection["champions"][task]
    spec = get_model_spec(task, champ_id)
    metrics = get_model_metrics(task, champ_id)
    ready = status_map.get((task, champ_id), False)
    disp_count = len(selection["displayed_models"][task])
    cards.append(
        ChampionCard(
            task_label=TASK_HEADERS[task],
            badge="Ready champion" if ready else "Artifact missing",
            color="green" if ready else "blue",
            model=spec.display_name,
            highlights=(*_build_highlights(task, metrics), f"Enabled in GUI: {disp_count} model(s)"),
            rationale=spec.description,
        )
    )

cols = st.columns(3)
for col, item in zip(cols, cards, strict=True):
    with col.container(border=True, height="stretch"):
        st.badge(item.badge, icon=":material/verified:", color=item.color)
        st.subheader(item.task_label)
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
