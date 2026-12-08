"""Model artifacts inventory and reproducible local pipeline runner page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from hotel_ml.inference import artifact_status
from hotel_ml.pipeline import run_all

st.caption(
    "Pre-trained .joblib pipelines are loaded from `artifacts/`. "
    "Use the pipeline triggers below only when rebuilding models and charts locally."
)

status = artifact_status()
status_df = pd.DataFrame([{"artifact": k, **v} for k, v in status.items()])

with st.container(border=True):
    st.subheader("Saved artifact inventory", icon=":material/layers:")
    st.dataframe(
        status_df,
        hide_index=True,
        alt="Status, disk path, file size, and last updated timestamp of saved .joblib artifacts",
        column_config={
            "artifact": "Artifact key",
            "exists": st.column_config.CheckboxColumn("Ready", disabled=True),
            "path": "Artifact path",
            "size_mb": st.column_config.NumberColumn("Size (MB)", format="%.2f MB"),
            "updated_at": "Last updated",
        },
    )

with st.container(border=True):
    st.subheader("Rebuild local artifacts", icon=":material/play_arrow:")
    st.caption("Each run trains strictly on chronological splits, saves .joblib pipelines, and clears app caches.")
    selected_tasks = None
    with st.container(horizontal=True):
        if st.button("Run regression", icon=":material/payments:", key="run_reg_btn"):
            selected_tasks = ("regression",)
        if st.button("Run classification", icon=":material/event_busy:", key="run_clf_btn"):
            selected_tasks = ("classification",)
        if st.button("Run clustering", icon=":material/hub:", key="run_clust_btn"):
            selected_tasks = ("clustering",)
        if st.button("Run full pipeline", type="primary", icon=":material/refresh:", key="run_all_btn"):
            selected_tasks = ("regression", "classification", "clustering")

if selected_tasks is not None:
    with st.spinner(f"Running {', '.join(selected_tasks)}..."):
        summary = run_all(selected_tasks)
    st.cache_resource.clear()
    st.cache_data.clear()
    st.success("Training finished and Streamlit caches cleared.", icon=":material/check_circle:")
    st.json(summary)
