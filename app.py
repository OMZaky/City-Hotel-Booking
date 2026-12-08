"""Thin Streamlit application backed by hotel_ml pipelines and saved joblib artifacts."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from hotel_ml.config import (
    get_figures_dir,
    get_outputs_dir,
    get_tables_dir,
    resolve_path,
)
from hotel_ml.data import APPROVED_INPUT_COLUMNS, FORBIDDEN_COLUMNS
from hotel_ml.evaluation import apply_seaborn_theme
from hotel_ml.inference import (
    artifact_status,
    build_booking_row,
    load_model,
    predict_adr,
    predict_cancellation,
    predict_segment,
)
from hotel_ml.pipeline import run_all

st.set_page_config(
    page_title="City Hotel ML System",
    page_icon="H2",
    layout="wide",
)

apply_seaborn_theme()
TABLES_DIR = get_tables_dir()
FIGURES_DIR = get_figures_dir()

PRESETS: dict[str, dict] = {
    "Leisure Couple (Summer OTA)": {
        "lead_time": 65,
        "arrival_date": dt.date(2017, 7, 15),
        "weekend_nights": 2,
        "week_nights": 3,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "room_type": "A",
        "agent": "9",
        "customer_type": "Transient",
        "has_company": 0,
    },
    "Corporate Short Stay": {
        "lead_time": 5,
        "arrival_date": dt.date(2017, 6, 14),
        "weekend_nights": 0,
        "week_nights": 2,
        "adults": 1,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "market_segment": "Corporate",
        "distribution_channel": "Corporate",
        "room_type": "A",
        "agent": "no agent",
        "customer_type": "Transient",
        "has_company": 1,
    },
    "3-Adult Group / Large Room": {
        "lead_time": 120,
        "arrival_date": dt.date(2017, 8, 10),
        "weekend_nights": 1,
        "week_nights": 3,
        "adults": 3,
        "children": 0,
        "babies": 0,
        "meal": "HB",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "room_type": "D",
        "agent": "9",
        "customer_type": "Transient",
        "has_company": 0,
    },
}


@st.cache_data
def load_csv_cached(path_str: str) -> pd.DataFrame | None:
    p = Path(path_str)
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_json_cached(path_str: str) -> dict | None:
    p = Path(path_str)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


@st.cache_resource
def get_cached_model(key: str):
    return load_model(key)


def show_figure(filename: str, caption: str) -> None:
    path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Figure not found yet: {path.name}. Run `python run_pipeline.py` to generate it.")


def booking_input_form(key_prefix: str) -> pd.DataFrame:
    preset_name = st.selectbox(
        "Sample booking preset",
        list(PRESETS.keys()),
        key=f"{key_prefix}_preset",
    )
    d = PRESETS[preset_name]

    col1, col2, col3 = st.columns(3)
    with col1:
        lead_time = st.number_input("LeadTime (days)", min_value=0, max_value=800, value=d["lead_time"], key=f"{key_prefix}_lead")
        arrival_date = st.date_input("ArrivalDate", value=d["arrival_date"], key=f"{key_prefix}_date")
        weekend_nights = st.number_input("StaysInWeekendNights", min_value=0, max_value=30, value=d["weekend_nights"], key=f"{key_prefix}_wknd")
        week_nights = st.number_input("StaysInWeekNights", min_value=0, max_value=60, value=d["week_nights"], key=f"{key_prefix}_week")
        adults = st.number_input("Adults", min_value=1, max_value=10, value=d["adults"], key=f"{key_prefix}_adults")
    with col2:
        children = st.number_input("Children", min_value=0, max_value=10, value=d["children"], key=f"{key_prefix}_children")
        babies = st.number_input("Babies", min_value=0, max_value=10, value=d["babies"], key=f"{key_prefix}_babies")
        meal_opts = ["BB", "HB", "FB", "SC", "Undefined"]
        meal = st.selectbox("Meal", meal_opts, index=meal_opts.index(d["meal"]), key=f"{key_prefix}_meal")
        seg_opts = ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary", "Aviation", "Undefined"]
        market_segment = st.selectbox("MarketSegment", seg_opts, index=seg_opts.index(d["market_segment"]), key=f"{key_prefix}_seg")
        ch_opts = ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
        distribution_channel = st.selectbox("DistributionChannel", ch_opts, index=ch_opts.index(d["distribution_channel"]), key=f"{key_prefix}_ch")
    with col3:
        room_opts = ["A", "B", "C", "D", "E", "F", "G", "P"]
        room_type = st.selectbox("ReservedRoomType", room_opts, index=room_opts.index(d["room_type"]), key=f"{key_prefix}_room")
        agent = st.text_input("Agent ID (or 'no agent')", value=d["agent"], key=f"{key_prefix}_agent")
        cust_opts = ["Transient", "Transient-Party", "Contract", "Group"]
        customer_type = st.selectbox("CustomerType", cust_opts, index=cust_opts.index(d["customer_type"]), key=f"{key_prefix}_cust")
        has_company = int(st.checkbox("HasCompany booking", value=bool(d["has_company"]), key=f"{key_prefix}_comp"))

    total_nights = int(weekend_nights) + int(week_nights)
    if total_nights < 1:
        st.warning("Total reserved nights adjusted to 1 to match the booking scope rule.")
        week_nights = 1

    return build_booking_row(
        lead_time=int(lead_time),
        arrival_date=arrival_date,
        stays_in_weekend_nights=int(weekend_nights),
        stays_in_week_nights=int(week_nights),
        adults=int(adults),
        children=float(children),
        babies=int(babies),
        meal=meal,
        market_segment=market_segment,
        distribution_channel=distribution_channel,
        reserved_room_type=room_type,
        agent=agent,
        customer_type=customer_type,
        has_company=has_company,
    )


def page_overview() -> None:
    st.title("City Hotel (H2) Booking Demand ML System")
    st.write("Chronological, leakage-free machine learning pipeline covering ADR regression, cancellation classification, and unsupervised booking segmentation.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw H2 Rows", "79,330")
    c2.metric("Cleaned Rows", "78,676")
    c3.metric("Approved Booking Inputs", f"{len(APPROVED_INPUT_COLUMNS)}")
    c4.metric("Chronological Test Rows", "13,321")

    splits_df = load_csv_cached(str(TABLES_DIR / "data_quality_split_diagnostics.csv"))
    if splits_df is not None:
        st.subheader("Chronological Splits & Feature Drift")
        st.dataframe(splits_df, width="stretch", hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        show_figure("eda_train_overview.png", "Training-only EDA Overview")
    with col_b:
        show_figure("eda_train_correlations.png", "Training-only Numeric Correlations")
    show_figure("split_censoring_and_drift.png", "Split Censoring & Seasonal Drift")


def page_comparison() -> None:
    st.title("Model Comparison & PCA / LDA Analysis")
    tab_reg, tab_clf, tab_dr = st.tabs(["Regression (ADR)", "Classification (IsCanceled)", "PCA & LDA Synthesis"])

    with tab_reg:
        reg_df = load_csv_cached(str(TABLES_DIR / "regression_iteration_log.csv"))
        if reg_df is not None:
            done_reg = reg_df[reg_df["status"].isin(["completed_local", "completed_colab"]) & reg_df["test_r2"].notna()].copy()
            st.dataframe(done_reg[["model_family", "run_id", "val_rmse", "val_r2", "test_mae", "test_rmse", "test_r2", "decision"]], width="stretch", hide_index=True)
            fig, ax = plt.subplots(figsize=(9, 4.2))
            sns.barplot(data=done_reg, x="test_r2", y="run_id", hue="model_family", dodge=False, ax=ax)
            ax.set(title="Regression Test R2 Across Runs", xlabel="Test R2", ylabel="")
            st.pyplot(fig)
            plt.close(fig)

    with tab_clf:
        clf_df = load_csv_cached(str(TABLES_DIR / "classification_iteration_log.csv"))
        if clf_df is not None:
            done_clf = clf_df[clf_df["test_roc_auc"].notna()].copy()
            st.dataframe(done_clf[["model_family", "run_id", "val_roc_auc", "test_accuracy", "test_balanced_accuracy", "test_f1", "test_roc_auc", "test_pr_auc", "decision"]], width="stretch", hide_index=True)
            fig, ax = plt.subplots(figsize=(9, 4.8))
            sns.barplot(data=done_clf, x="test_roc_auc", y="run_id", hue="model_family", dodge=False, ax=ax)
            ax.set(title="Classification Test ROC-AUC Across Runs", xlabel="Test ROC-AUC", ylabel="", xlim=(0.55, 0.80))
            st.pyplot(fig)
            plt.close(fig)

    with tab_dr:
        st.write("Comparison of dimensionality reduction impact across tasks:")
        dr_summary = pd.DataFrame([
            {"task": "Regression Ridge", "without_dr": "Val R2 0.5477", "with_pca95": "Val R2 0.5179", "with_lda": "n/a", "takeaway": "PCA drops high-variance signal"},
            {"task": "Classification XGBoost", "without_dr": "Val AUC 0.7018", "with_pca95": "Val AUC 0.6047", "with_lda": "Val AUC 0.6447", "takeaway": "Original tree features clearly win"},
            {"task": "Classification MLP", "without_dr": "Val AUC 0.6494", "with_pca95": "Val AUC 0.6103", "with_lda": "Val AUC 0.6531 (3.8x faster)", "takeaway": "Supervised LDA 1D beats original for MLP"},
            {"task": "Classification KNN", "without_dr": "Val AUC 0.5967", "with_pca95": "Val AUC 0.5570", "with_lda": "Val AUC 0.5918 (6.7x faster)", "takeaway": "LDA keeps ranking with 6.7x speedup"},
            {"task": "Clustering K-Means", "without_dr": "Sil 0.1915 (34D)", "with_pca95": "Sil 0.2076 (PCA 90%, 9 PCs)", "with_lda": "n/a (unsupervised)", "takeaway": "PCA 90% denoises distances"},
            {"task": "Clustering GMM", "without_dr": "Sil 0.1814 (34D)", "with_pca95": "Sil 0.2087 (PCA 90%, 9 PCs)", "with_lda": "n/a (unsupervised)", "takeaway": "Enables tied/full Gaussian covariances"},
        ])
        st.dataframe(dr_summary, width="stretch", hide_index=True)
        show_figure("linear_regression_pca_variance.png", "PCA Cumulative Explained Variance")


def page_tuning() -> None:
    st.title("Hyperparameter Tuning Inspector")
    choice = st.selectbox("Select task log", ["Regression (ADR)", "Classification (IsCanceled)", "Clustering (Segments)"])
    file_map = {
        "Regression (ADR)": ("regression_iteration_log.csv", "regression_winner_audit.csv"),
        "Classification (IsCanceled)": ("classification_iteration_log.csv", "classification_winner_audit.csv"),
        "Clustering (Segments)": ("clustering_iteration_log.csv", "clustering_winner_audit.csv"),
    }
    log_file, audit_file = file_map[choice]
    log_df = load_csv_cached(str(TABLES_DIR / log_file))
    audit_df = load_csv_cached(str(TABLES_DIR / audit_file))

    if log_df is not None:
        st.subheader("All Logged Experiments")
        families = ["All"] + sorted(log_df["model_family"].dropna().unique().tolist())
        fam = st.selectbox("Filter model family", families)
        view = log_df if fam == "All" else log_df[log_df["model_family"] == fam]
        st.dataframe(view, width="stretch", hide_index=True)

    if audit_df is not None:
        st.subheader("Final Winner Audit")
        st.dataframe(audit_df, width="stretch", hide_index=True)


def page_adr_predictor() -> None:
    st.title("ADR Regression Predictor (Hybrid Ridge + XGBoost)")
    booking_df = booking_input_form("adr")
    st.write("Approved 18-column input preview:", booking_df)

    status = artifact_status()["regression"]
    if not status["exists"]:
        st.warning("Missing regression artifact (`hybrid_ridge_xgb_model.joblib`). Run `python run_pipeline.py --task regression` or open Artifacts & Training.")
        return

    model = get_cached_model("regression")
    pred_adr = predict_adr(booking_df, model=model)
    lin_part, res_part = model.predict_components(booking_df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted ADR", f"{pred_adr:.2f} EUR")
    c2.metric("Ridge Trend Base", f"{float(lin_part[0]):.2f} EUR")
    c3.metric("XGBoost Residual Adj.", f"{float(res_part[0]):+.2f} EUR")
    c4.metric("Champion Test R2", "0.7481 (RMSE 20.90 EUR)")

    c_a, c_b = st.columns(2)
    with c_a:
        show_figure("reg_hybrid_actual_vs_pred.png", "Test Actual vs Predicted ADR")
    with c_b:
        show_figure("reg_hybrid_residuals.png", "Test Residuals")


def page_cancellation_predictor() -> None:
    st.title("Cancellation Classifier Predictor (XGBoost Run 2)")
    booking_df = booking_input_form("clf")

    opt1, opt2 = st.columns(2)
    with opt1:
        mode = st.radio(
            "Model variant",
            ["Balanced (spw=1.41, best BalAcc/F1)", "Calibrated (spw=1.0, ECE 0.0310)"],
            horizontal=True,
        )
    with opt2:
        threshold = st.slider("Decision threshold", min_value=0.20, max_value=0.80, value=0.50, step=0.01)

    calibrated = mode.startswith("Calibrated")
    art_key = "classification_calibrated" if calibrated else "classification_balanced"
    if not artifact_status()[art_key]["exists"]:
        st.warning(f"Missing `{art_key}` artifact. Run `python run_pipeline.py --task classification` or open Artifacts & Training.")
        return

    model = get_cached_model(art_key)
    res = predict_cancellation(booking_df, threshold=threshold, calibrated=calibrated, model=model)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Prediction", res["label"])
    c2.metric("Cancel Probability", f"{res['probability']:.1%}")
    c3.metric("Risk Band", res["risk_band"])
    c4.metric("Test ROC-AUC / PR-AUC", "0.7728 / 0.6941" if not calibrated else "0.7715 / 0.6927")

    c_a, c_b = st.columns(2)
    with c_a:
        show_figure("clf_xgb_confusion_matrix.png", "Test Confusion Matrix (Balanced)")
    with c_b:
        show_figure("clf_xgb_roc_pr.png", "Test ROC & Precision-Recall Curves")


def page_clustering() -> None:
    st.title("Clustering Analysis Explorer")
    audit_df = load_csv_cached(str(TABLES_DIR / "clustering_winner_audit.csv"))
    log_df = load_csv_cached(str(TABLES_DIR / "clustering_iteration_log.csv"))
    if audit_df is not None:
        st.subheader("Champion Clustering Comparison (PCA 90%, 9 PCs)")
        st.dataframe(audit_df, width="stretch", hide_index=True)
    if log_df is not None:
        with st.expander("All Clustering Runs (K-Means, Agglomerative, GMM, e-means)"):
            st.dataframe(log_df, width="stretch", hide_index=True)

    st.subheader("Live Booking Segment Lookup")
    booking_df = booking_input_form("clust")
    st_map = artifact_status()
    if st_map["clustering_kmeans"]["exists"] and st_map["clustering_gmm"]["exists"]:
        km_res = predict_segment(booking_df, method="kmeans", model=get_cached_model("clustering_kmeans"))
        gmm_res = predict_segment(booking_df, method="gmm", model=get_cached_model("clustering_gmm"))
        col1, col2 = st.columns(2)
        col1.metric("K-Means Segment (k=6)", f"Cluster {km_res['cluster_id']}: {km_res['segment_name']}")
        col2.metric("GMM Macro Segment (k=3)", f"Cluster {gmm_res['cluster_id']}: {gmm_res['segment_name']} ({gmm_res['confidence']:.1%})")
    else:
        st.info("Clustering artifacts missing locally. Run `python run_pipeline.py --task clustering` to enable live segment assignment.")

    out_dir = get_outputs_dir("clustering")
    km_prof = load_csv_cached(str(out_dir / "kmeans_profiles.csv"))
    gmm_prof = load_csv_cached(str(out_dir / "gmm_profiles.csv"))
    if km_prof is not None:
        st.subheader("K-Means (k=6) Segment Profiles (Post-hoc ADR & IsCanceled)")
        st.dataframe(km_prof, width="stretch", hide_index=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
        sns.barplot(data=km_prof, x="cluster", y="posthoc_mean_adr", color="steelblue", ax=axes[0])
        axes[0].set(title="Mean ADR by K-Means Cluster", xlabel="Cluster", ylabel="Mean ADR (EUR)")
        sns.barplot(data=km_prof, x="cluster", y="posthoc_cancel_rate", color="coral", ax=axes[1])
        axes[1].set(title="Cancellation Rate by K-Means Cluster", xlabel="Cluster", ylabel="Cancellation Rate")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    if gmm_prof is not None:
        st.subheader("GMM (k=3) Macro Segment Profiles")
        st.dataframe(gmm_prof, width="stretch", hide_index=True)

    c_a, c_b = st.columns(2)
    with c_a:
        show_figure("clust_kmeans_pca2d.png", "K-Means 2D PCA Cluster Projection")
    with c_b:
        show_figure("clust_agg_dendrogram.png", "Agglomerative Ward Dendrogram (5,000 rows)")


def page_artifacts() -> None:
    st.title("Model Artifacts & Reproducible Pipeline Runner")
    st.write("Pre-trained `.joblib` pipelines are loaded from `artifacts/`. Use the controls below only when rebuilding artifacts locally.")

    status = artifact_status()
    status_df = pd.DataFrame([{"artifact": k, **v} for k, v in status.items()])
    st.dataframe(status_df, width="stretch", hide_index=True)

    col1, col2, col3, col4 = st.columns(4)
    selected_tasks = None
    if col1.button("Run Regression"):
        selected_tasks = ("regression",)
    if col2.button("Run Classification"):
        selected_tasks = ("classification",)
    if col3.button("Run Clustering"):
        selected_tasks = ("clustering",)
    if col4.button("Run Full Pipeline"):
        selected_tasks = ("regression", "classification", "clustering")

    if selected_tasks is not None:
        with st.spinner(f"Running {', '.join(selected_tasks)}..."):
            summary = run_all(selected_tasks)
        st.cache_resource.clear()
        st.cache_data.clear()
        st.success("Training finished and caches cleared.")
        st.json(summary)


def page_leakage_audit() -> None:
    st.title("Selected Champion Models & Leakage Audit")
    st.subheader("Selected Deployed Models")
    winners = pd.DataFrame([
        {"task": "Regression (ADR)", "model": "Hybrid Ridge(alpha=200) + XGBoost", "test_score": "R2 0.7481 | RMSE 20.90 EUR | MAE 15.30 EUR | WAPE 12.71%", "why_selected": "Captures multi-year inflation trend via Ridge plus non-linear booking residuals via XGBoost."},
        {"task": "Classification (IsCanceled)", "model": "XGBoost Run 2 Balanced (spw=1.41) + Calibrated (spw=1.0)", "test_score": "ROC-AUC 0.7728 | PR-AUC 0.6941 | BalAcc 0.7005 | Top-10% lift 2.35x", "why_selected": "Best chronological ranking and balanced recall/precision without Year leakage."},
        {"task": "Clustering (Segments)", "model": "K-Means (k=6, PCA 90%) + GMM (k=3, tied, PCA 90%)", "test_score": "Sil 0.2076 / 0.2087 | 68.87 EUR ADR spread | 39.21 pp cancel spread", "why_selected": "Separates high-risk advance groups from stable short-notice corporate bookings strictly unsupervised."},
    ])
    st.dataframe(winners, width="stretch", hide_index=True)

    st.subheader("Booking-Time Leakage Audit")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Approved Booking-Time Inputs (18 columns)**")
        st.code("\n".join(APPROVED_INPUT_COLUMNS))
    with col2:
        st.markdown("**Excluded Post-Booking / Leakage Columns**")
        st.code("\n".join(FORBIDDEN_COLUMNS))
    st.write(
        "Key integrity checks: chronological boundaries verified (`0` overlap between `final_train` and `test`), "
        "`Agent` rare-level grouping fit strictly inside pipelines, `ADR = 5400` cap applied to training rows only, "
        "and `HasKids` replaces sparse `Children`/`Babies` counts only inside unsupervised clustering distances."
    )


PAGES = {
    "Overview & EDA": page_overview,
    "Model Comparison & PCA/LDA": page_comparison,
    "Tuning Inspector": page_tuning,
    "ADR Predictor": page_adr_predictor,
    "Cancellation Predictor": page_cancellation_predictor,
    "Clustering Explorer": page_clustering,
    "Artifacts & Training": page_artifacts,
    "Selected Models & Leakage Audit": page_leakage_audit,
}

with st.sidebar:
    st.header("Navigation")
    selected_page = st.radio("Go to", list(PAGES.keys()))
    st.caption(f"Project root: `{resolve_path('.')}`")

PAGES[selected_page]()
