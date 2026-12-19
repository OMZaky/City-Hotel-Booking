import pandas as pd
import streamlit as st

from common import (
    TABLES_DIR,
    classification_summary,
    clean_decision_label,
    load_csv_cached,
    regression_summary,
    show_clustering_audit,
)

st.caption("Browse baseline, tuned, and dimensionality-reduction experiment logs and champion audits.")

FILE_MAP = {
    "Regression (ADR)": ("regression_iteration_log.csv", "regression_winner_audit.csv"),
    "Classification (IsCanceled)": (None, None),
    "Clustering (Segments)": ("clustering_iteration_log.csv", "clustering_winner_audit.csv"),
}

def _format_series(series, fmt):
    out = []
    for val in series:
        if pd.isna(val):
            out.append("-")
        else:
            try:
                out.append(fmt.format(float(val)))
            except (TypeError, ValueError):
                out.append(str(val))
    return out


task_choice = st.segmented_control(
    "Task log",
    list(FILE_MAP.keys()),
    default="Regression (ADR)",
    required=True,
    key="tuning_task_choice",
)
if task_choice in FILE_MAP:
    task_key = task_choice
else:
    task_key = "Regression (ADR)"



def show_regression_models():
    reg_df = regression_summary()
    with st.container(border=True):
        st.subheader("Unified regression models in src", icon=":material/science:")
        st.caption(
            "Live test scores from `outputs/regression/model_metrics.json` on the team's 85/15 GroupShuffleSplit."
        )
        st.dataframe(
            reg_df[["model", "status", "source", "features", "r2", "rmse", "mae"]],
            hide_index=True,
            alt="Summary of the 5 regression models in src",
            column_config={
                "model": st.column_config.TextColumn("Model", pinned=True),
                "status": "Status",
                "source": "Source file",
                "features": st.column_config.TextColumn("Feature set", width="large"),
                "r2": st.column_config.NumberColumn("Test R2", format="%.4f"),
                "rmse": st.column_config.NumberColumn("Test RMSE", format="€%.2f"),
                "mae": st.column_config.NumberColumn("Test MAE", format="€%.2f"),
            },
        )


def show_classification_models():
    """Classification: show the 6 models that exist in src/hotel_ml/classification, as trained."""
    clf_df = classification_summary()

    with st.container(border=True):
        st.subheader("Hyperparameters used in src", icon=":material/science:")
        st.caption(
            "Each value is read from the trained pipeline in `artifacts/classification/`. They are the best settings "
            "from the grid or random search in `notebooks/classification/`, copied into the `src` file shown."
        )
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


if task_key == "Regression (ADR)":
    show_regression_models()
    st.stop()
if task_key == "Classification (IsCanceled)":
    show_classification_models()
    st.stop()

log_file, audit_file = FILE_MAP[task_key]
log_df = load_csv_cached(str(TABLES_DIR / log_file))
audit_df = load_csv_cached(str(TABLES_DIR / audit_file))

if log_df is not None:
    include_extra = st.toggle(
        "Include validation probes, DR checks, and other reference runs",
        value=False,
        key=f"tuning_all_{task_key}",
    )

    if include_extra or task_key == "Clustering (Segments)":
        base_df = log_df.copy()
    else:
        base_df = log_df[log_df["status"].isin(["completed_local", "completed_colab"])].copy()

    families = ["All"] + sorted(base_df["model_family"].dropna().unique().tolist())
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Logged experiments", icon=":material/science:")
        st.space("stretch")
        selected_family = st.selectbox("Filter by model family", families, width=260, key=f"tuning_family_{task_key}")

    if selected_family == "All":
        view = base_df.copy()
    else:
        view = base_df[base_df["model_family"] == selected_family].copy()
    view["decision"] = view["decision"].map(clean_decision_label)

    with st.container(border=True):
        st.caption(f"Showing {len(view)} runs from `{log_file}`.")
        if task_key == "Regression (ADR)":
            disp = view[
                [
                    "model_family",
                    "run_id",
                    "val_rmse",
                    "val_r2",
                    "test_mae",
                    "test_rmse",
                    "test_r2",
                    "mean_test_residual",
                    "decision",
                    "change_summary",
                ]
            ].copy()
            for col, fmt in [
                ("val_rmse", "€{:.2f}"),
                ("val_r2", "{:.4f}"),
                ("test_mae", "€{:.2f}"),
                ("test_rmse", "€{:.2f}"),
                ("test_r2", "{:.4f}"),
            ]:
                disp[col] = _format_series(disp[col], fmt)
            disp["mean_test_residual"] = disp["mean_test_residual"].fillna("-")
            st.dataframe(
                disp,
                hide_index=True,
                alt=f"Regression tuning log filtered by {selected_family}",
                column_config={
                    "model_family": "Model family",
                    "run_id": st.column_config.TextColumn("Run", pinned=True),
                    "val_rmse": "Val RMSE",
                    "val_r2": "Val R2",
                    "test_mae": "Test MAE",
                    "test_rmse": "Test RMSE",
                    "test_r2": "Test R2",
                    "mean_test_residual": "Mean residual",
                    "decision": "Status",
                    "change_summary": st.column_config.TextColumn("Configuration summary", width="large"),
                },
            )
        else:
            st.dataframe(
                view[
                    [
                        "model_family",
                        "run_id",
                        "sample_rows",
                        "n_clusters",
                        "min_cluster_share",
                        "silhouette",
                        "davies_bouldin",
                        "calinski_harabasz",
                        "fit_sec",
                        "decision",
                        "change_summary",
                    ]
                ],
                hide_index=True,
                alt=f"Clustering experiment log filtered by {selected_family}",
                column_config={
                    "model_family": "Algorithm",
                    "run_id": st.column_config.TextColumn("Run", pinned=True),
                    "sample_rows": st.column_config.NumberColumn("Rows", format="%,d"),
                    "n_clusters": st.column_config.NumberColumn("k", format="%d"),
                    "min_cluster_share": st.column_config.NumberColumn("Min share", format="percent"),
                    "silhouette": st.column_config.NumberColumn("Silhouette", format="%.4f"),
                    "davies_bouldin": st.column_config.NumberColumn("Davies-Bouldin", format="%.4f"),
                    "calinski_harabasz": st.column_config.NumberColumn("Calinski-Harabasz", format="%,.1f"),
                    "fit_sec": st.column_config.NumberColumn("Fit time", format="%.2f s"),
                    "decision": "Status",
                    "change_summary": st.column_config.TextColumn("Configuration summary", width="large"),
                },
            )
else:
    st.info(f"Missing log file `{log_file}`.", icon=":material/info:")

if audit_df is not None:
    with st.container(border=True):
        st.subheader("Final winner audit", icon=":material/verified:")
        st.caption(f"Post-selection chronological audit from `{audit_file}`.")
        if task_key == "Regression (ADR)":
            st.dataframe(
                audit_df,
                hide_index=True,
                alt="Test error comparison between Tuned Ridge and Champion Hybrid Ridge + XGBoost",
                column_config={
                    "model": st.column_config.TextColumn("Model", pinned=True),
                    "mae": st.column_config.NumberColumn("MAE", format="€%.2f"),
                    "rmse": st.column_config.NumberColumn("RMSE", format="€%.2f"),
                    "r2": st.column_config.NumberColumn("Test R2", format="%.4f"),
                    "medae": st.column_config.NumberColumn("Median AE", format="€%.2f"),
                    "p90_abs_err": st.column_config.NumberColumn("P90 abs err", format="€%.2f"),
                    "wape_pct": st.column_config.NumberColumn("WAPE", format="%.2f%%"),
                    "mean_residual": st.column_config.NumberColumn("Mean residual", format="€%.2f"),
                    "residual_std": st.column_config.NumberColumn("Residual std", format="€%.2f"),
                    "train_seconds": st.column_config.NumberColumn("Train time", format="%.2f s"),
                },
            )
        else:
            show_clustering_audit(
                audit_df,
                alt="Internal validity, ARI agreement, and ADR/cancellation spreads for clustering champions",
            )
