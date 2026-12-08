"""Hyperparameter tuning and experiment log inspector page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from common import TABLES_DIR, clean_decision_label, load_csv_cached

st.caption(
    "Inspect every baseline, tuned configuration, dimensionality probe, "
    "and champion audit table saved during model development."
)

FILE_MAP = {
    "Regression (ADR)": ("regression_iteration_log.csv", "regression_winner_audit.csv"),
    "Classification (IsCanceled)": ("classification_iteration_log.csv", "classification_winner_audit.csv"),
    "Clustering (Segments)": ("clustering_iteration_log.csv", "clustering_winner_audit.csv"),
}

CLF_AUDIT_ROWS = [
    ("scale_pos_weight", "Class balance weight (spw)", "{:.4f}"),
    ("threshold", "Decision threshold", "{:.2f}"),
    ("roc_auc", "ROC-AUC", "{:.4f}"),
    ("pr_auc", "Precision-Recall AUC", "{:.4f}"),
    ("accuracy", "Accuracy", "{:.2%}"),
    ("balanced_accuracy", "Balanced accuracy", "{:.2%}"),
    ("precision", "Precision (cancel)", "{:.2%}"),
    ("recall", "Recall (cancel)", "{:.2%}"),
    ("f1", "F1 score", "{:.4f}"),
    ("specificity", "Specificity", "{:.2%}"),
    ("fpr", "False positive rate", "{:.2%}"),
    ("npv", "Negative predictive value", "{:.2%}"),
    ("youden_j", "Youden J", "{:.4f}"),
    ("mcc", "Matthews correlation (MCC)", "{:.4f}"),
    ("cohen_kappa", "Cohen kappa", "{:.4f}"),
    ("brier_score", "Brier score", "{:.4f}"),
    ("log_loss", "Log loss", "{:.4f}"),
    ("ece_10bin", "Expected calibration error (10-bin)", "{:.4f}"),
    ("top10_precision", "Top-10% precision", "{:.2%}"),
    ("top10_lift", "Top-10% lift", "{:.2f}x"),
    ("top10_capture", "Top-10% capture", "{:.2%}"),
    ("top20_precision", "Top-20% precision", "{:.2%}"),
    ("top20_lift", "Top-20% lift", "{:.2f}x"),
    ("top20_capture", "Top-20% capture", "{:.2%}"),
]


def _fmt_opt(val, fmt: str) -> str:
    if pd.isna(val):
        return "-"
    try:
        return fmt.format(float(val))
    except (TypeError, ValueError):
        return str(val)


task_choice = st.segmented_control(
    "Task log",
    list(FILE_MAP.keys()),
    default="Regression (ADR)",
    required=True,
    key="tuning_task_choice",
)

task_key = (
    task_choice if isinstance(task_choice, str) and task_choice in FILE_MAP else "Regression (ADR)"
)
log_file, audit_file = FILE_MAP[task_key]
log_df = load_csv_cached(str(TABLES_DIR / log_file))
audit_df = load_csv_cached(str(TABLES_DIR / audit_file))

if log_df is not None:
    include_extra = st.toggle(
        "Include validation probes, DR checks, and colleague references",
        value=False,
        key=f"tuning_all_{task_key}",
    )

    if include_extra or task_key == "Clustering (Segments)":
        base_df = log_df.copy()
    elif task_key == "Regression (ADR)":
        base_df = log_df[log_df["status"].isin(["completed_local", "completed_colab"])].copy()
    else:
        base_df = log_df[
            log_df["test_roc_auc"].notna() & (log_df["decision"] != "diagnostic")
        ].copy()

    families = ["All", *sorted(base_df["model_family"].dropna().unique().tolist())]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.subheader("Logged experiments", icon=":material/science:")
        st.space("stretch")
        selected_family = st.selectbox(
            "Filter by model family",
            families,
            width=260,
            key=f"tuning_family_{task_key}",
        )

    view = base_df if selected_family == "All" else base_df[base_df["model_family"] == selected_family].copy()
    view = view.copy()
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
                disp[col] = disp[col].map(lambda v, f=fmt: _fmt_opt(v, f))
            disp["mean_test_residual"] = disp["mean_test_residual"].fillna("-")
            st.dataframe(
                disp,
                hide_index=True,
                alt=f"Chronological regression tuning log filtered by {selected_family}",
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
        elif task_key == "Classification (IsCanceled)":
            disp = view[
                [
                    "model_family",
                    "run_id",
                    "val_roc_auc",
                    "val_pr_auc",
                    "test_accuracy",
                    "test_balanced_accuracy",
                    "test_f1",
                    "test_roc_auc",
                    "test_pr_auc",
                    "decision",
                    "change_summary",
                ]
            ].copy()
            for col, fmt in [
                ("val_roc_auc", "{:.4f}"),
                ("val_pr_auc", "{:.4f}"),
                ("test_accuracy", "{:.1%}"),
                ("test_balanced_accuracy", "{:.1%}"),
                ("test_f1", "{:.4f}"),
                ("test_roc_auc", "{:.4f}"),
                ("test_pr_auc", "{:.4f}"),
            ]:
                disp[col] = disp[col].map(lambda v, f=fmt: _fmt_opt(v, f))
            st.dataframe(
                disp,
                hide_index=True,
                alt=f"Chronological classification tuning log filtered by {selected_family}",
                column_config={
                    "model_family": "Model family",
                    "run_id": st.column_config.TextColumn("Run", pinned=True),
                    "val_roc_auc": "Val AUC",
                    "val_pr_auc": "Val PR-AUC",
                    "test_accuracy": "Test accuracy",
                    "test_balanced_accuracy": "Balanced acc",
                    "test_f1": "Test F1",
                    "test_roc_auc": "Test ROC-AUC",
                    "test_pr_auc": "Test PR-AUC",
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
                alt="Chronological test error breakdown comparing Tuned Ridge and Champion Hybrid Ridge + XGBoost",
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
        elif task_key == "Classification (IsCanceled)" and len(audit_df) >= 2:
            bal_row = audit_df.iloc[0]
            cal_row = audit_df.iloc[1]
            tidy = pd.DataFrame(
                [
                    {
                        "Metric": label,
                        str(bal_row["model"]): fmt.format(float(bal_row[col])),
                        str(cal_row["model"]): fmt.format(float(cal_row[col])),
                    }
                    for col, label, fmt in CLF_AUDIT_ROWS
                    if col in audit_df.columns
                ]
            )
            st.dataframe(
                tidy,
                hide_index=True,
                alt="Full 24-metric comparison between Balanced XGBoost and Calibrated XGBoost champions",
                column_config={
                    "Metric": st.column_config.TextColumn("Metric", pinned=True),
                },
            )
        else:
            clust_disp = audit_df.copy()
            clust_disp["mean_max_prob"] = clust_disp["mean_max_prob"].map(
                lambda x: "-" if pd.isna(x) else f"{x:.1%}"
            )
            clust_disp["share_ge_090"] = clust_disp["share_ge_090"].map(
                lambda x: "-" if pd.isna(x) else f"{x:.1%}"
            )
            st.dataframe(
                clust_disp,
                hide_index=True,
                alt="Internal validity, ARI agreement, and post-hoc ADR and cancellation spreads for clustering champions",
                column_config={
                    "model": st.column_config.TextColumn("Model", pinned=True),
                    "n_clusters": st.column_config.NumberColumn("k", format="%d"),
                    "min_cluster_share": st.column_config.NumberColumn("Min share", format="percent"),
                    "silhouette": st.column_config.NumberColumn("Silhouette", format="%.4f"),
                    "davies_bouldin": st.column_config.NumberColumn("Davies-Bouldin", format="%.4f"),
                    "calinski_harabasz": st.column_config.NumberColumn("Calinski-Harabasz", format="%,.1f"),
                    "adr_spread_eur": st.column_config.NumberColumn("ADR spread", format="€%.2f"),
                    "cancel_spread_pp": st.column_config.NumberColumn("Cancel spread", format="%.2f pp"),
                    "ari_vs_kmeans": st.column_config.NumberColumn("ARI vs KMeans", format="%.4f"),
                    "ari_vs_gmm": st.column_config.NumberColumn("ARI vs GMM", format="%.4f"),
                    "mean_max_prob": "Mean confidence",
                    "share_ge_090": "Share >= 90%",
                },
            )
