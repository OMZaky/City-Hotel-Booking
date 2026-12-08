"""Overview and exploratory data analysis page."""

from __future__ import annotations

import streamlit as st

from common import TABLES_DIR, load_csv_cached, load_json_cached, show_figure
from hotel_ml.data import APPROVED_INPUT_COLUMNS

SPLIT_LABELS = {
    "train": "Train",
    "validation": "Validation",
    "final_train": "Final train",
    "test": "Test",
}

st.caption(
    "Chronological, leakage-free ML pipeline for City Hotel (H2) ADR regression, "
    "cancellation classification, and unsupervised guest segmentation."
)

audit_summary = load_json_cached(str(TABLES_DIR / "data_quality_audit_summary.json")) or {}
clean_audit = audit_summary.get("cleaning_audit", {})
split_audit = audit_summary.get("split_integrity", {})

raw_rows = clean_audit.get("raw_rows")
cleaned_rows = clean_audit.get("cleaned_rows")
removed_rows = clean_audit.get("total_removed")
test_rows = split_audit.get("test_rows")

with st.grid(4):
    st.metric(
        "Raw H2 bookings",
        f"{int(raw_rows):,}" if raw_rows is not None else "n/a",
        delta="Full hotel subset",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Cleaned bookings",
        f"{int(cleaned_rows):,}" if cleaned_rows is not None else "n/a",
        delta=f"-{int(removed_rows):,} invalid rows" if removed_rows is not None else "Validated scope",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Booking-time inputs",
        f"{len(APPROVED_INPUT_COLUMNS)}",
        delta="Leakage-checked schema",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Chronological test rows",
        f"{int(test_rows):,}" if test_rows is not None else "n/a",
        delta="2017 booking holdout",
        delta_color="off",
        border=True,
        height="stretch",
    )

splits_df = load_csv_cached(str(TABLES_DIR / "data_quality_split_diagnostics.csv"))
if splits_df is not None:
    display_splits = splits_df.copy()
    display_splits["split"] = display_splits["split"].map(lambda s: SPLIT_LABELS.get(str(s), str(s)))
    with st.container(border=True):
        st.subheader("Chronological splits and feature drift", icon=":material/date_range:")
        st.caption(
            "Strict booking-date boundaries prevent any overlap between training and test periods."
        )
        st.dataframe(
            display_splits,
            hide_index=True,
            alt="Row counts, booking dates, arrival windows, cancellation rates, and ADR stats across chronological splits",
            column_config={
                "split": st.column_config.TextColumn("Split", pinned=True),
                "rows": st.column_config.NumberColumn("Rows", format="%,d"),
                "booking_start": "Booking start",
                "booking_end": "Booking end",
                "arrival_start": "Arrival start",
                "arrival_end": "Arrival end",
                "lead_time_median": st.column_config.NumberColumn("Median lead", format="%.0f d"),
                "lead_time_max": st.column_config.NumberColumn("Max lead", format="%d d"),
                "cancel_rate": st.column_config.NumberColumn("Cancel rate", format="percent"),
                "adr_mean": st.column_config.NumberColumn("Mean ADR", format="€%.2f"),
                "adr_median": st.column_config.NumberColumn("Median ADR", format="€%.2f"),
                "adr_max": st.column_config.NumberColumn("Max ADR", format="€%.2f"),
                "zero_adr_rows": st.column_config.NumberColumn("Zero-ADR rows", format="%,d"),
                "adr_over_500_rows": st.column_config.NumberColumn("ADR > €500", format="%,d"),
                "missing_children_rows": st.column_config.NumberColumn("Missing children", format="%,d"),
                "unique_agents": st.column_config.NumberColumn("Unique agents", format="%,d"),
                "unseen_agents_vs_prior_train": st.column_config.NumberColumn("Unseen agents", format="%,d"),
            },
        )

col_a, col_b = st.columns(2)
with col_a.container(border=True, height="stretch"):
    show_figure(
        "eda_train_overview.png",
        "Training-only ADR and cancellation distributions across segments",
        alt="ADR distribution and cancellation rates segmented by customer and market attributes in the training split",
    )
with col_b.container(border=True, height="stretch"):
    show_figure(
        "eda_train_correlations.png",
        "Training-only numeric feature correlations",
        alt="Correlation heatmap of numeric booking features showing lead time and stay counts against ADR and cancellations",
    )

with st.container(border=True):
    show_figure(
        "split_censoring_and_drift.png",
        "Booking-date split censoring and seasonal arrival drift",
        alt="Booking volume and ADR inflation progression from 2015 through 2017 across train, validation, and test splits",
    )
