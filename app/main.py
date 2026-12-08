"""Multipage Streamlit entrypoint backed by hotel_ml registry and saved artifacts."""

from __future__ import annotations

import streamlit as st

from common import TABLES_DIR, load_json_cached
from hotel_ml.inference import artifact_status

st.set_page_config(
    page_icon=":material/hotel:",
    layout="wide",
)

pages = {
    "Overview": [
        st.Page(
            "views/overview.py",
            title="Overview and EDA",
            icon=":material/dashboard:",
            url_path="overview",
            default=True,
            help=(
                "Dataset scope, chronological train/validation/test splits, "
                "and training-only exploratory charts for City Hotel (H2)."
            ),
        ),
        st.Page(
            "views/model_comparison.py",
            title="Model comparison",
            icon=":material/bar_chart:",
            url_path="model_comparison",
            help=(
                "Side-by-side chronological evaluation for ADR regression, "
                "cancellation classification, clustering, and PCA versus LDA."
            ),
        ),
        st.Page(
            "views/tuning_inspector.py",
            title="Tuning inspector",
            icon=":material/tune:",
            url_path="tuning_inspector",
            help=(
                "Full experiment logs and champion audits across regression, "
                "classification, and clustering runs."
            ),
        ),
    ],
    "Predictors": [
        st.Page(
            "views/adr_predictor.py",
            title="ADR predictor",
            icon=":material/payments:",
            url_path="adr_predictor",
            help=(
                "Predict nightly ADR using any registered regression model "
                "with live decomposition or benchmark comparison."
            ),
        ),
        st.Page(
            "views/cancellation_predictor.py",
            title="Cancellation predictor",
            icon=":material/event_busy:",
            url_path="cancellation_predictor",
            help=(
                "Score booking cancellation risk using any registered classifier "
                "and an adjustable probability threshold."
            ),
        ),
        st.Page(
            "views/clustering_explorer.py",
            title="Clustering explorer",
            icon=":material/hub:",
            url_path="clustering_explorer",
            help=(
                "Assign a booking to unsupervised segments across any registered "
                "clustering model and inspect post-hoc spreads."
            ),
        ),
    ],
    "System": [
        st.Page(
            "views/artifacts_pipeline.py",
            title="Artifacts and pipeline",
            icon=":material/model_training:",
            url_path="artifacts_pipeline",
            help=(
                "Inspect saved .joblib artifacts on disk and rebuild "
                "champions, selected models, or all models locally."
            ),
        ),
        st.Page(
            "views/leakage_audit.py",
            title="Champions and audit",
            icon=":material/verified_user:",
            url_path="leakage_audit",
            help=(
                "Summary of champion models alongside the 18 approved "
                "booking-time inputs and excluded post-booking leakage columns."
            ),
        ),
    ],
}

current_page = st.navigation(pages, position="sidebar")

with st.sidebar:
    records = artifact_status()
    ready_count = sum(1 for r in records if r["exists"])
    total_count = len(records)
    if total_count > 0 and ready_count == total_count:
        st.badge(
            f"{ready_count}/{total_count} models ready",
            icon=":material/check_circle:",
            color="green",
        )
    else:
        st.badge(
            f"{ready_count}/{total_count} models ready",
            icon=":material/warning:",
            color="orange",
        )

    audit_summary = load_json_cached(str(TABLES_DIR / "data_quality_audit_summary.json")) or {}
    cleaned_rows = audit_summary.get("cleaning_audit", {}).get("cleaned_rows")
    rows_text = f"{int(cleaned_rows):,}" if cleaned_rows is not None else "n/a"
    st.caption(f"City Hotel (H2) · {rows_text} valid bookings")

st.title(current_page.title, icon=current_page.icon, anchor=False)
current_page.run()
