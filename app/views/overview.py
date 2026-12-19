import pandas as pd
import streamlit as st

from common import TABLES_DIR, load_json_cached, show_figure

st.caption("Dataset scope, unified 85/15 GroupShuffleSplit summary, and exploratory plots for City Hotel (H2).")

summary = load_json_cached(str(TABLES_DIR / "app_split_summary.json")) or {}
raw_rows = summary.get("raw_rows")
cleaned_rows = summary.get("cleaned_rows")
removed_rows = summary.get("removed_rows")
splits = summary.get("splits", [])

reg_test_rows = None
clf_test_rows = None
for row in splits:
    if row.get("task") == "Regression" and "Test" in str(row.get("split", "")):
        reg_test_rows = row.get("rows")
    if row.get("task") == "Classification" and "Test" in str(row.get("split", "")):
        clf_test_rows = row.get("rows")

if raw_rows is not None:
    raw_text = f"{int(raw_rows):,}"
else:
    raw_text = "n/a"

if cleaned_rows is not None:
    cleaned_text = f"{int(cleaned_rows):,}"
else:
    cleaned_text = "n/a"

if removed_rows is not None:
    cleaned_delta = f"-{int(removed_rows):,} invalid rows"
else:
    cleaned_delta = "Validated scope"

if reg_test_rows is not None:
    reg_test_text = f"{int(reg_test_rows):,}"
else:
    reg_test_text = "n/a"

if clf_test_rows is not None:
    clf_test_text = f"{int(clf_test_rows):,}"
else:
    clf_test_text = "n/a"

with st.grid(4):
    st.metric(
        "Raw H2 bookings",
        raw_text,
        delta="Full hotel subset",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Cleaned bookings",
        cleaned_text,
        delta=cleaned_delta,
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Regression test rows",
        reg_test_text,
        delta="85/15 GroupShuffleSplit",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Classification test rows",
        clf_test_text,
        delta="85/15 GroupShuffleSplit",
        delta_color="off",
        border=True,
        height="stretch",
    )

if splits:
    with st.container(border=True):
        st.subheader("Unified splits used by the saved models", icon=":material/splitscreen:")
        st.caption("Exact row counts and summary stats matching the current .joblib artifacts.")
        st.dataframe(
            pd.DataFrame(splits),
            hide_index=True,
            alt="Row counts, lead time, cancellation rate, and ADR stats for each model split",
            column_config={
                "task": st.column_config.TextColumn("Task", pinned=True),
                "split": st.column_config.TextColumn("Split", width="medium"),
                "rows": st.column_config.NumberColumn("Rows", format="%,d"),
                "lead_time_median": st.column_config.NumberColumn("Median lead", format="%.0f d"),
                "cancel_rate": st.column_config.NumberColumn("Cancel rate", format="percent"),
                "adr_mean": st.column_config.NumberColumn("Mean ADR", format="€%.2f"),
                "adr_median": st.column_config.NumberColumn("Median ADR", format="€%.2f"),
                "adr_max": st.column_config.NumberColumn("Max ADR", format="€%.2f"),
            },
        )
else:
    st.info("Split summary missing. Run `python -m hotel_ml.app_assets`.", icon=":material/info:")

col_a, col_b = st.columns(2)
with col_a.container(border=True, height="stretch"):
    show_figure(
        "eda_adr_cancel_overview.png",
        "Mean ADR and cancellation rate by market segment (cleaned H2)",
        alt="Horizontal bar charts of mean ADR and cancellation rates across market segments",
    )
with col_b.container(border=True, height="stretch"):
    show_figure(
        "eda_feature_correlations.png",
        "Numeric feature correlations (cleaned H2)",
        alt="Correlation heatmap of numeric booking features against ADR and cancellations",
    )
