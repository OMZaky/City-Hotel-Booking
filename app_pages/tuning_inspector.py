"""Hyperparameter tuning and experiment log inspector page."""

from __future__ import annotations

import streamlit as st

from app_pages._common import TABLES_DIR, load_csv_cached

st.caption(
    "Inspect every baseline, tuned configuration, dimensionality probe, "
    "and champion audit table saved during model development."
)

FILE_MAP = {
    "Regression (ADR)": ("regression_iteration_log.csv", "regression_winner_audit.csv"),
    "Classification (IsCanceled)": ("classification_iteration_log.csv", "classification_winner_audit.csv"),
    "Clustering (Segments)": ("clustering_iteration_log.csv", "clustering_winner_audit.csv"),
}

task_choice = st.segmented_control(
    "Task log",
    list(FILE_MAP.keys()),
    default="Regression (ADR)",
    required=True,
    key="tuning_task_choice",
)

log_file, audit_file = FILE_MAP[task_choice]
log_df = load_csv_cached(str(TABLES_DIR / log_file))
audit_df = load_csv_cached(str(TABLES_DIR / audit_file))

if log_df is not None:
    families = ["All"] + sorted(log_df["model_family"].dropna().unique().tolist())
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Logged experiments", icon=":material/science:")
        st.space("stretch")
        selected_family = st.selectbox(
            "Filter by model family",
            families,
            width=260,
            key=f"tuning_family_{task_choice}",
        )

    view = log_df if selected_family == "All" else log_df[log_df["model_family"] == selected_family]
    with st.container(border=True):
        st.caption(f"Showing {len(view)} of {len(log_df)} logged runs from `{log_file}`.")
        st.dataframe(
            view,
            hide_index=True,
            alt=f"Chronological experiment log rows for {task_choice} filtered by {selected_family}",
        )
else:
    st.info(f"Missing log file `{log_file}`.", icon=":material/info:")

if audit_df is not None:
    with st.container(border=True):
        st.subheader("Final winner audit", icon=":material/verified:")
        st.caption(f"Post-selection evaluation breakdown from `{audit_file}`.")
        st.dataframe(
            audit_df,
            hide_index=True,
            alt=f"Final champion audit metrics for {task_choice}",
        )
