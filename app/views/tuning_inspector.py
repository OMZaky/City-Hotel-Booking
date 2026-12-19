import streamlit as st

from common import (
    TABLES_DIR,
    classification_summary,
    clustering_summary,
    load_csv_cached,
    regression_summary,
)

st.caption("Compare untuned baselines against tuned configurations and inspect hyperparameters used in src.")

TASKS = [
    "Regression (ADR)",
    "Classification (IsCanceled)",
    "Clustering (Segments)",
]

task_choice = st.segmented_control(
    "Task",
    TASKS,
    default="Regression (ADR)",
    required=True,
    key="tuning_task_choice",
)
if task_choice in TASKS:
    task_key = task_choice
else:
    task_key = "Regression (ADR)"


def show_baseline_vs_tuned(task_name, primary_label, sec_label, primary_fmt, sec_fmt):
    bvt_df = load_csv_cached(str(TABLES_DIR / "baseline_vs_tuned.csv"))
    if bvt_df is None:
        st.info("Missing `baseline_vs_tuned.csv`. Run `python -m hotel_ml.app_assets`.", icon=":material/info:")
        return

    sub = bvt_df[bvt_df["task"] == task_name].copy()
    if sub.empty:
        return

    with st.container(border=True):
        st.subheader("Baseline (untuned) vs. Tuned comparison", icon=":material/compare_arrows:")
        st.caption(
            "Default untuned baselines measured on the exact same unified splits as the tuned models in `src/`."
        )
        st.dataframe(
            sub[
                [
                    "model",
                    "baseline_score",
                    "tuned_score",
                    "delta",
                    "baseline_secondary",
                    "tuned_secondary",
                    "optimization_criterion",
                    "search_space",
                ]
            ],
            hide_index=True,
            alt=f"Baseline vs tuned {task_name} comparison across all models",
            column_config={
                "model": st.column_config.TextColumn("Model", pinned=True),
                "baseline_score": st.column_config.NumberColumn(f"Baseline {primary_label}", format=primary_fmt),
                "tuned_score": st.column_config.NumberColumn(f"Tuned {primary_label}", format=primary_fmt),
                "delta": st.column_config.NumberColumn("Delta", format="%+.4f"),
                "baseline_secondary": st.column_config.NumberColumn(f"Baseline {sec_label}", format=sec_fmt),
                "tuned_secondary": st.column_config.NumberColumn(f"Tuned {sec_label}", format=sec_fmt),
                "optimization_criterion": "Criterion",
                "search_space": st.column_config.TextColumn("Search space", width="large"),
            },
        )


def show_regression_models():
    show_baseline_vs_tuned("regression", "R2", "RMSE", "%.4f", "€%.2f")
    reg_df = regression_summary(include_params=True)
    with st.container(border=True):
        st.subheader("Hyperparameters used in src", icon=":material/science:")
        st.caption("Read directly from the model builders in `src/hotel_ml/regression/`.")
        st.dataframe(
            reg_df[["model", "status", "source", "features", "hyperparameters"]],
            hide_index=True,
            alt="Hyperparameters and feature sets of each regression model in src",
            column_config={
                "model": st.column_config.TextColumn("Model", pinned=True),
                "status": "Status",
                "source": "Source file",
                "features": st.column_config.TextColumn("Feature set", width="medium"),
                "hyperparameters": st.column_config.TextColumn("Hyperparameters", width="large"),
            },
        )

    with st.container(border=True):
        st.subheader("Test metrics (85/15 GroupShuffleSplit)", icon=":material/verified:")
        st.caption("Live test scores from `outputs/regression/model_metrics.json`.")
        st.dataframe(
            reg_df[["model", "status", "r2", "rmse", "mae", "n_train", "n_test"]],
            hide_index=True,
            alt="Test R2, RMSE, MAE, and split counts for each regression model in src",
            column_config={
                "model": st.column_config.TextColumn("Model", pinned=True),
                "status": "Status",
                "r2": st.column_config.NumberColumn("Test R2", format="%.4f"),
                "rmse": st.column_config.NumberColumn("Test RMSE", format="€%.2f"),
                "mae": st.column_config.NumberColumn("Test MAE", format="€%.2f"),
                "n_train": st.column_config.NumberColumn("Train rows", format="%,d"),
                "n_test": st.column_config.NumberColumn("Test rows", format="%,d"),
            },
        )


def show_classification_models():
    show_baseline_vs_tuned("classification", "AUC", "F1", "%.4f", "%.4f")
    clf_df = classification_summary(include_params=True)
    with st.container(border=True):
        st.subheader("Hyperparameters used in src", icon=":material/science:")
        st.caption("Read directly from the model builders in `src/hotel_ml/classification/`.")
        st.dataframe(
            clf_df[["model", "status", "source", "preprocessing", "hyperparameters"]],
            hide_index=True,
            alt="Hyperparameters and preprocessing of each classification model in src",
            column_config={
                "model": st.column_config.TextColumn("Model", pinned=True),
                "status": "Status",
                "source": "Source file",
                "preprocessing": st.column_config.TextColumn("Preprocessing", width="medium"),
                "hyperparameters": st.column_config.TextColumn("Hyperparameters", width="large"),
            },
        )

    with st.container(border=True):
        st.subheader("Test confusion counts (cutoff 0.5)", icon=":material/verified:")
        st.caption("Positive class = canceled. From `outputs/classification/model_metrics.json`.")
        st.dataframe(
            clf_df[["model", "tp", "fn", "fp", "tn", "precision", "recall", "f1"]],
            hide_index=True,
            alt="Confusion counts and precision, recall, F1 on the test split for each classification model",
            column_config={
                "model": st.column_config.TextColumn("Model", pinned=True),
                "tp": st.column_config.NumberColumn("Caught cancels (TP)", format="%,d"),
                "fn": st.column_config.NumberColumn("Missed cancels (FN)", format="%,d"),
                "fp": st.column_config.NumberColumn("False alarms (FP)", format="%,d"),
                "tn": st.column_config.NumberColumn("Correct stays (TN)", format="%,d"),
                "precision": st.column_config.NumberColumn("Precision", format="percent"),
                "recall": st.column_config.NumberColumn("Recall", format="percent"),
                "f1": st.column_config.NumberColumn("F1", format="%.4f"),
            },
        )


def show_clustering_models():
    show_baseline_vs_tuned("clustering", "Sil", "DB", "%.4f", "%.4f")
    clust_df = clustering_summary(include_params=True)
    with st.container(border=True):
        st.subheader("Hyperparameters used in src", icon=":material/science:")
        st.caption(
            "Read directly from the builders in `src/hotel_ml/clustering/` (Agglomerative is a 2,000-row sample reference)."
        )
        st.dataframe(
            clust_df[["model", "status", "source", "features", "hyperparameters"]],
            hide_index=True,
            alt="Hyperparameters and input features of each clustering model in src",
            column_config={
                "model": st.column_config.TextColumn("Model", pinned=True),
                "status": "Status",
                "source": "Source file",
                "features": st.column_config.TextColumn("Features", width="medium"),
                "hyperparameters": st.column_config.TextColumn("Hyperparameters", width="large"),
            },
        )

    with st.container(border=True):
        st.subheader("Internal validity and post-hoc spreads", icon=":material/verified:")
        st.caption("Live metrics from `outputs/clustering/model_metrics.json`.")
        st.dataframe(
            clust_df[
                [
                    "model",
                    "status",
                    "n_clusters",
                    "silhouette",
                    "davies_bouldin",
                    "calinski_harabasz",
                    "adr_spread_eur",
                    "cancel_spread_pp",
                    "mean_max_prob",
                ]
            ],
            hide_index=True,
            alt="Clustering validity metrics and post-hoc spreads for each clustering model",
            column_config={
                "model": st.column_config.TextColumn("Model", pinned=True),
                "status": "Status",
                "n_clusters": st.column_config.NumberColumn("k", format="%d"),
                "silhouette": st.column_config.NumberColumn("Silhouette", format="%.4f"),
                "davies_bouldin": st.column_config.NumberColumn("Davies-Bouldin", format="%.4f"),
                "calinski_harabasz": st.column_config.NumberColumn("Calinski-Harabasz", format="%,.1f"),
                "adr_spread_eur": st.column_config.NumberColumn("ADR spread", format="€%.2f"),
                "cancel_spread_pp": st.column_config.NumberColumn("Cancel spread", format="%.2f pp"),
                "mean_max_prob": st.column_config.NumberColumn("Mean confidence", format="percent"),
            },
        )


if task_key == "Regression (ADR)":
    show_regression_models()
elif task_key == "Classification (IsCanceled)":
    show_classification_models()
else:
    show_clustering_models()
