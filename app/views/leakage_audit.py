import pandas as pd
import streamlit as st

from hotel_ml.data import APPROVED_INPUT_COLUMNS, FORBIDDEN_COLUMNS
from hotel_ml.inference import artifact_status
from hotel_ml.registry import get_champion, get_model_metrics, get_models

st.caption("Active champions and the 18 booking-time inputs vs 12 excluded leakage columns.")

APPROVED_GROUPS = {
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

FORBIDDEN_REASONS = {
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


def _highlights(task, metrics):
    lines = []
    if task == "regression":
        if "r2" in metrics:
            lines.append(f"Test R2: {metrics['r2']:.4f}")
        if "rmse" in metrics and "mae" in metrics:
            lines.append(f"RMSE: €{metrics['rmse']:.2f} | MAE: €{metrics['mae']:.2f}")
    elif task == "classification":
        if "roc_auc" in metrics:
            line = f"Test ROC-AUC: {metrics['roc_auc']:.4f}"
            if "pr_auc" in metrics:
                line = f"{line} | PR-AUC: {metrics['pr_auc']:.4f}"
            lines.append(line)
        if "balanced_accuracy" in metrics and "f1" in metrics:
            lines.append(f"BalAcc: {metrics['balanced_accuracy']:.2%} | F1: {metrics['f1']:.4f}")
    else:
        if "silhouette" in metrics:
            if "n_clusters" in metrics:
                lines.append(f"k={int(metrics['n_clusters'])} | Silhouette: {metrics['silhouette']:.4f}")
            else:
                lines.append(f"Silhouette: {metrics['silhouette']:.4f}")
        if "adr_spread_eur" in metrics:
            lines.append(f"ADR spread: €{metrics['adr_spread_eur']:.2f}")
        if "cancel_spread_pp" in metrics:
            lines.append(f"Cancel spread: {metrics['cancel_spread_pp']:.2f} pp")

    if not lines:
        return ["Metrics recorded after training"]
    return lines


status_map = {}
for r in artifact_status():
    status_map[(r["task"], r["model_id"])] = r["exists"]

cols = st.columns(3)
tasks = ("regression", "classification", "clustering")
for i in range(len(tasks)):
    col = cols[i]
    task = tasks[i]
    spec = get_champion(task)
    metrics = get_model_metrics(task, spec.model_id)
    ready = status_map.get((task, spec.model_id), False)
    bullets = _highlights(task, metrics) + [f"Registered models: {len(get_models(task))}"]

    with col.container(border=True, height="stretch"):
        if ready:
            st.badge("Ready champion", icon=":material/verified:", color="green")
        else:
            st.badge("Artifact missing", icon=":material/verified:", color="blue")
        st.subheader(TASK_HEADERS[task])
        st.markdown(f"**{spec.display_name}**")
        bullet_lines = []
        for b in bullets:
            bullet_lines.append(f"- {b}")
        st.markdown("\n".join(bullet_lines))
        st.caption(spec.description)

st.space("small")

with st.container(border=True):
    st.subheader("Booking-time leakage audit", icon=":material/shield:")
    st.caption("Predictions only use fields known when a booking is made; post-booking columns are blocked.")

    approved_rows = []
    for col in APPROVED_INPUT_COLUMNS:
        approved_rows.append({"Column": col, "Feature group": APPROVED_GROUPS.get(col, "Booking attribute")})
    approved_df = pd.DataFrame(approved_rows)

    forbidden_rows = []
    for col in sorted(FORBIDDEN_COLUMNS):
        forbidden_rows.append({"Column": col, "Why excluded": FORBIDDEN_REASONS.get(col, "Post-booking leakage field")})
    forbidden_df = pd.DataFrame(forbidden_rows)

    c_app, c_forb = st.columns(2)
    with c_app:
        st.markdown(f"**Approved booking-time inputs ({len(approved_df)})**")
        st.dataframe(
            approved_df,
            hide_index=True,
            alt="18 approved booking-time input columns and their feature groups",
            column_config={"Column": st.column_config.TextColumn("Column", pinned=True), "Feature group": "Feature group"},
        )
    with c_forb:
        st.markdown(f"**Excluded post-booking / leakage columns ({len(forbidden_df)})**")
        st.dataframe(
            forbidden_df,
            hide_index=True,
            alt="12 excluded post-booking leakage columns and why each is blocked",
            column_config={
                "Column": st.column_config.TextColumn("Column", pinned=True),
                "Why excluded": st.column_config.TextColumn("Why excluded", width="large"),
            },
        )

    st.markdown(
        "**Verified integrity guards**\n"
        "- All supervised models in `src/` share the team's 85/15 `GroupShuffleSplit` so exact duplicate bookings never split across train and test.\n"
        "- `MLP`, `Hybrid Ridge + XGBoost`, and `Linear SVM` use strictly booking-time features (no `DepositType`, `AssignedRoomType`, or post-booking columns).\n"
        "- Rare `Agent` frequency grouping (`min_frequency`) and scaling are fit inside training pipelines only.\n"
        "- Clustering uses only `LeadTime`, `Adults`, and `Children` (no target columns `ADR` or `IsCanceled`)."
    )
