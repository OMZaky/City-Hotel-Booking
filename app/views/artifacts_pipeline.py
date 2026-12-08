"""Model artifacts inventory and reproducible local pipeline runner page."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from common import FIGURES_DIR
from hotel_ml.config import resolve_path
from hotel_ml.inference import artifact_status
from hotel_ml.pipeline import run_all

ARTIFACT_LABELS: dict[str, str] = {
    "regression": "ADR Hybrid Ridge + XGBoost",
    "classification_balanced": "Cancellation XGBoost (Balanced spw=1.41)",
    "classification_calibrated": "Cancellation XGBoost (Calibrated spw=1.0)",
    "clustering_kmeans": "Clustering K-Means (k=6, PCA 90%)",
    "clustering_gmm": "Clustering GMM (k=3, tied PCA 90%)",
}

st.caption(
    "Pre-trained .joblib pipelines are loaded from `artifacts/`. "
    "Use the pipeline triggers below only when rebuilding models and charts locally."
)

status = artifact_status()
project_root = resolve_path(".")
ready_count = sum(1 for info in status.values() if info["exists"])
total_mb = sum(float(info.get("size_mb", 0.0)) for info in status.values() if info["exists"])
figure_count = len(list(FIGURES_DIR.glob("*.png"))) if FIGURES_DIR.exists() else 0

with st.grid(3):
    st.metric(
        "Models ready",
        f"{ready_count} / {len(status)}",
        delta="All artifacts loaded" if ready_count == len(status) else "Rebuild required",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Total artifact size",
        f"{total_mb:.2f} MB",
        delta="Compressed .joblib bundles",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Generated figures",
        f"{figure_count}",
        delta="Saved under reports/figures",
        delta_color="off",
        border=True,
        height="stretch",
    )

rows = []
for key, info in status.items():
    raw_path = Path(info["path"])
    try:
        rel_path = raw_path.relative_to(project_root).as_posix()
    except ValueError:
        rel_path = raw_path.name
    rows.append(
        {
            "model": ARTIFACT_LABELS.get(key, key),
            "artifact": key,
            "exists": bool(info["exists"]),
            "rel_path": rel_path,
            "size_mb": float(info.get("size_mb", 0.0)),
            "updated_at": info.get("updated_at") or "Not built",
        }
    )

status_df = pd.DataFrame(rows)

with st.container(border=True):
    st.subheader("Saved artifact inventory", icon=":material/layers:")
    st.dataframe(
        status_df,
        hide_index=True,
        alt="Status, relative path, file size, and last updated timestamp of saved .joblib artifacts",
        column_config={
            "model": st.column_config.TextColumn("Model", width="medium", pinned=True),
            "artifact": "Artifact key",
            "exists": st.column_config.CheckboxColumn("Ready", disabled=True),
            "rel_path": st.column_config.TextColumn("Artifact path", width="medium"),
            "size_mb": st.column_config.NumberColumn("Size (MB)", format="%.2f MB"),
            "updated_at": "Last updated",
        },
    )

with st.container(border=True):
    st.subheader("Rebuild local artifacts", icon=":material/play_arrow:")
    st.caption(
        "Each run trains strictly on chronological splits, saves .joblib pipelines, "
        "and clears app caches."
    )
    selected_tasks: tuple[str, ...] | None = None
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
