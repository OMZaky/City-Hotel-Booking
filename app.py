"""Multipage Streamlit entrypoint backed by hotel_ml pipelines and saved artifacts."""

from __future__ import annotations

import streamlit as st

from hotel_ml.inference import artifact_status

st.set_page_config(
    page_icon=":material/hotel:",
    layout="wide",
)

pages = {
    "Overview": [
        st.Page(
            "app_pages/overview.py",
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
            "app_pages/model_comparison.py",
            title="Model comparison",
            icon=":material/bar_chart:",
            url_path="model_comparison",
            help=(
                "Side-by-side chronological evaluation for ADR regression, "
                "cancellation classification, and PCA versus LDA synthesis."
            ),
        ),
        st.Page(
            "app_pages/tuning_inspector.py",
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
            "app_pages/adr_predictor.py",
            title="ADR predictor",
            icon=":material/payments:",
            url_path="adr_predictor",
            help=(
                "Predict nightly ADR using the Hybrid Ridge and XGBoost "
                "model with linear trend and residual decomposition."
            ),
        ),
        st.Page(
            "app_pages/cancellation_predictor.py",
            title="Cancellation predictor",
            icon=":material/event_busy:",
            url_path="cancellation_predictor",
            help=(
                "Score booking cancellation risk with balanced or calibrated "
                "XGBoost and an adjustable probability threshold."
            ),
        ),
        st.Page(
            "app_pages/clustering_explorer.py",
            title="Clustering explorer",
            icon=":material/hub:",
            url_path="clustering_explorer",
            help=(
                "Assign a booking to unsupervised K-Means and GMM segments "
                "and inspect post-hoc ADR and cancellation spreads."
            ),
        ),
    ],
    "System": [
        st.Page(
            "app_pages/artifacts_pipeline.py",
            title="Artifacts and pipeline",
            icon=":material/model_training:",
            url_path="artifacts_pipeline",
            help=(
                "Check saved .joblib model artifacts on disk and rebuild "
                "individual or full ML tasks reproducibly."
            ),
        ),
        st.Page(
            "app_pages/leakage_audit.py",
            title="Champions and audit",
            icon=":material/verified_user:",
            url_path="leakage_audit",
            help=(
                "Summary of selected champion models alongside the 18 approved "
                "booking-time inputs and excluded post-booking leakage columns."
            ),
        ),
    ],
}

current_page = st.navigation(pages, position="sidebar")

with st.sidebar:
    status = artifact_status()
    ready_count = sum(1 for info in status.values() if info["exists"])
    total_count = len(status)
    if ready_count == total_count:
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
    st.caption("City Hotel (H2) · 78,676 valid bookings")

st.title(current_page.title, icon=current_page.icon, anchor=False)
current_page.run()
