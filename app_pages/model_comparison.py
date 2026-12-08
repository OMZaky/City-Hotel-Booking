"""Model comparison and dimensionality reduction synthesis page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app_pages._common import TABLES_DIR, load_csv_cached, show_figure

st.caption(
    "Compare every valid chronological model run across regression, classification, "
    "and PCA versus LDA dimensionality reduction."
)

view = st.segmented_control(
    "Evaluation view",
    ["Regression (ADR)", "Classification (IsCanceled)", "PCA and LDA"],
    default="Regression (ADR)",
    required=True,
    key="comparison_view",
)

if view == "Regression (ADR)":
    reg_df = load_csv_cached(str(TABLES_DIR / "regression_iteration_log.csv"))
    if reg_df is None:
        st.info("Regression iteration log not found.", icon=":material/info:")
    else:
        done_reg = (
            reg_df[
                reg_df["status"].isin(["completed_local", "completed_colab"])
                & reg_df["test_r2"].notna()
            ]
            .sort_values("test_r2", ascending=True)
            .copy()
        )
        with st.container(border=True):
            st.markdown("**Test R2 across regression runs**")
            st.caption("Hybrid Ridge + XGBoost leads at 0.7481 by combining linear year trend with non-linear residuals.")
            chart_df = done_reg[["run_id", "test_r2", "test_rmse", "test_mae"]].copy()
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": "3%", "right": "6%", "top": 16, "bottom": 24, "containLabel": True},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "value", "name": "Test R2", "min": 0.25, "max": 0.80},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Test R2",
                            "encode": {
                                "x": "test_r2",
                                "y": "run_id",
                                "tooltip": ["test_r2", "test_rmse", "test_mae"],
                            },
                        }
                    ],
                },
                height=max(260, 64 + 30 * len(chart_df)),
                alt="Chronological test R2 scores by regression run, with Hybrid Ridge plus XGBoost highest at 0.7481",
            )

        with st.container(border=True):
            st.markdown("**Regression run ledger**")
            st.dataframe(
                done_reg[
                    [
                        "model_family",
                        "run_id",
                        "val_rmse",
                        "val_r2",
                        "test_mae",
                        "test_rmse",
                        "test_r2",
                        "decision",
                    ]
                ].sort_values("test_r2", ascending=False),
                hide_index=True,
                alt="Validation and chronological test error metrics for completed ADR regression runs",
                column_config={
                    "model_family": "Model family",
                    "run_id": "Run",
                    "val_rmse": st.column_config.NumberColumn("Val RMSE", format="%.2f EUR"),
                    "val_r2": st.column_config.NumberColumn("Val R2", format="%.4f"),
                    "test_mae": st.column_config.NumberColumn("Test MAE", format="%.2f EUR"),
                    "test_rmse": st.column_config.NumberColumn("Test RMSE", format="%.2f EUR"),
                    "test_r2": st.column_config.NumberColumn("Test R2", format="%.4f"),
                    "decision": "Status",
                },
            )

elif view == "Classification (IsCanceled)":
    clf_df = load_csv_cached(str(TABLES_DIR / "classification_iteration_log.csv"))
    if clf_df is None:
        st.info("Classification iteration log not found.", icon=":material/info:")
    else:
        done_clf = (
            clf_df[clf_df["test_roc_auc"].notna()]
            .sort_values("test_roc_auc", ascending=True)
            .copy()
        )
        with st.container(border=True):
            st.markdown("**Test ROC-AUC across classification runs**")
            st.caption("XGBoost models achieve top ranking above 0.77 ROC-AUC under chronological evaluation.")
            chart_df = done_clf[
                ["run_id", "test_roc_auc", "test_pr_auc", "test_f1", "test_balanced_accuracy"]
            ].copy()
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": "3%", "right": "6%", "top": 16, "bottom": 24, "containLabel": True},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "value", "name": "Test ROC-AUC", "min": 0.55, "max": 0.80},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Test ROC-AUC",
                            "encode": {
                                "x": "test_roc_auc",
                                "y": "run_id",
                                "tooltip": ["test_roc_auc", "test_pr_auc", "test_f1", "test_balanced_accuracy"],
                            },
                        }
                    ],
                },
                height=max(300, 64 + 28 * len(chart_df)),
                alt="Chronological test ROC-AUC scores across classification runs, topped by XGBoost around 0.7728",
            )

        with st.container(border=True):
            st.markdown("**Classification run ledger**")
            st.dataframe(
                done_clf[
                    [
                        "model_family",
                        "run_id",
                        "val_roc_auc",
                        "test_accuracy",
                        "test_balanced_accuracy",
                        "test_f1",
                        "test_roc_auc",
                        "test_pr_auc",
                        "decision",
                    ]
                ].sort_values("test_roc_auc", ascending=False),
                hide_index=True,
                alt="Validation and chronological test classification metrics for all completed models",
                column_config={
                    "model_family": "Model family",
                    "run_id": "Run",
                    "val_roc_auc": st.column_config.NumberColumn("Val AUC", format="%.4f"),
                    "test_accuracy": st.column_config.NumberColumn("Accuracy", format="percent"),
                    "test_balanced_accuracy": st.column_config.NumberColumn("Balanced acc", format="percent"),
                    "test_f1": st.column_config.NumberColumn("F1", format="%.4f"),
                    "test_roc_auc": st.column_config.NumberColumn("Test ROC-AUC", format="%.4f"),
                    "test_pr_auc": st.column_config.NumberColumn("Test PR-AUC", format="%.4f"),
                    "decision": "Status",
                },
            )

else:
    dr_summary = pd.DataFrame(
        [
            {
                "task": "Regression Ridge",
                "without_dr": "Val R2 0.5477",
                "with_pca": "Val R2 0.5179 (PCA 95%)",
                "with_lda": "n/a",
                "takeaway": "PCA drops high-variance price signals",
            },
            {
                "task": "Classification XGBoost",
                "without_dr": "Val AUC 0.7018",
                "with_pca": "Val AUC 0.6047 (PCA 95%)",
                "with_lda": "Val AUC 0.6447 (LDA 1D)",
                "takeaway": "Original tree features clearly win",
            },
            {
                "task": "Classification MLP",
                "without_dr": "Val AUC 0.6494",
                "with_pca": "Val AUC 0.6103 (PCA 95%)",
                "with_lda": "Val AUC 0.6531 (3.8x faster)",
                "takeaway": "Supervised LDA 1D beats raw features for MLP",
            },
            {
                "task": "Classification KNN",
                "without_dr": "Val AUC 0.5967",
                "with_pca": "Val AUC 0.5570 (PCA 95%)",
                "with_lda": "Val AUC 0.5918 (6.7x faster)",
                "takeaway": "LDA retains ranking with 6.7x speedup",
            },
            {
                "task": "Clustering K-Means",
                "without_dr": "Sil 0.1915 (34D)",
                "with_pca": "Sil 0.2076 (PCA 90%, 9 PCs)",
                "with_lda": "n/a (unsupervised)",
                "takeaway": "PCA 90% denoises Euclidean distances",
            },
            {
                "task": "Clustering GMM",
                "without_dr": "Sil 0.1814 (34D)",
                "with_pca": "Sil 0.2087 (PCA 90%, 9 PCs)",
                "with_lda": "n/a (unsupervised)",
                "takeaway": "Enables stable tied Gaussian covariances",
            },
        ]
    )
    with st.container(border=True):
        st.markdown("**Dimensionality reduction synthesis across tasks**")
        st.caption("Summary of PCA (unsupervised variance) and LDA (supervised class projection) trade-offs.")
        st.dataframe(
            dr_summary,
            hide_index=True,
            alt="Comparison showing PCA hurts supervised regression and trees while improving unsupervised clustering and LDA speeds up MLP and KNN",
            column_config={
                "task": "Task and model",
                "without_dr": "Original features",
                "with_pca": "PCA reduced",
                "with_lda": "Supervised LDA",
                "takeaway": "Takeaway",
            },
        )

    with st.container(border=True):
        show_figure(
            "linear_regression_pca_variance.png",
            "PCA cumulative explained variance across booking features",
            alt="Cumulative explained variance curve showing principal component count needed for 90 and 95 percent variance",
        )
