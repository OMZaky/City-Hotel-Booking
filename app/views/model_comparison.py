"""Model comparison and dimensionality reduction synthesis page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from common import (
    TABLES_DIR,
    clean_decision_label,
    load_csv_cached,
    short_run_label,
    show_figure,
)

st.caption(
    "Compare every valid chronological model run across regression, classification, "
    "unsupervised clustering, and PCA versus LDA dimensionality reduction."
)

view = st.segmented_control(
    "Evaluation view",
    ["Regression (ADR)", "Classification (IsCanceled)", "Clustering (Segments)", "PCA and LDA"],
    default="Regression (ADR)",
    required=True,
    key="comparison_view",
)

active_view = view if isinstance(view, str) else "Regression (ADR)"

if active_view == "Regression (ADR)":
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
        done_reg["run_label"] = done_reg["run_id"].map(short_run_label)
        done_reg["decision_label"] = done_reg["decision"].map(clean_decision_label)

        with st.container(border=True):
            st.markdown("**Test R2 across regression runs**")
            st.caption("Hybrid Ridge + XGBoost leads at 0.7481 by combining linear year trend with non-linear residuals.")
            chart_df = done_reg[["run_label", "test_r2", "test_rmse", "test_mae"]].copy()
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": "3%", "right": "6%", "top": 16, "bottom": 24, "containLabel": True},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "value", "name": "Test R2", "min": 0.25, "max": 0.80},
                    "yAxis": {
                        "type": "category",
                        "axisLabel": {"width": 195, "overflow": "truncate"},
                    },
                    "series": [
                        {
                            "type": "bar",
                            "name": "Test R2",
                            "encode": {
                                "x": "test_r2",
                                "y": "run_label",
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
                        "run_label",
                        "val_rmse",
                        "val_r2",
                        "test_mae",
                        "test_rmse",
                        "test_r2",
                        "decision_label",
                    ]
                ].sort_values("test_r2", ascending=False),
                hide_index=True,
                alt="Validation and chronological test error metrics for completed ADR regression runs",
                column_config={
                    "model_family": "Model family",
                    "run_label": st.column_config.TextColumn("Run", pinned=True),
                    "val_rmse": st.column_config.NumberColumn("Val RMSE", format="€%.2f"),
                    "val_r2": st.column_config.NumberColumn("Val R2", format="%.4f"),
                    "test_mae": st.column_config.NumberColumn("Test MAE", format="€%.2f"),
                    "test_rmse": st.column_config.NumberColumn("Test RMSE", format="€%.2f"),
                    "test_r2": st.column_config.NumberColumn("Test R2", format="%.4f"),
                    "decision_label": "Status",
                },
            )

elif active_view == "Classification (IsCanceled)":
    clf_df = load_csv_cached(str(TABLES_DIR / "classification_iteration_log.csv"))
    if clf_df is None:
        st.info("Classification iteration log not found.", icon=":material/info:")
    else:
        show_diag = st.toggle(
            "Include validation-threshold diagnostics",
            value=False,
            key="clf_cmp_diag",
        )
        mask = clf_df["test_roc_auc"].notna()
        if not show_diag:
            mask = mask & (clf_df["decision"] != "diagnostic")

        done_clf = clf_df[mask].sort_values("test_roc_auc", ascending=True).copy()
        done_clf["run_label"] = done_clf["run_id"].map(short_run_label)
        done_clf["decision_label"] = done_clf["decision"].map(clean_decision_label)

        with st.container(border=True):
            st.markdown("**Test ROC-AUC across classification runs**")
            st.caption("XGBoost models achieve top ranking above 0.77 ROC-AUC under chronological evaluation.")
            chart_df = done_clf[
                ["run_label", "test_roc_auc", "test_pr_auc", "test_f1", "test_balanced_accuracy"]
            ].copy()
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": "3%", "right": "6%", "top": 16, "bottom": 24, "containLabel": True},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "value", "name": "Test ROC-AUC", "min": 0.55, "max": 0.80},
                    "yAxis": {
                        "type": "category",
                        "axisLabel": {"width": 195, "overflow": "truncate"},
                    },
                    "series": [
                        {
                            "type": "bar",
                            "name": "Test ROC-AUC",
                            "encode": {
                                "x": "test_roc_auc",
                                "y": "run_label",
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
                        "run_label",
                        "val_roc_auc",
                        "test_accuracy",
                        "test_balanced_accuracy",
                        "test_f1",
                        "test_roc_auc",
                        "test_pr_auc",
                        "decision_label",
                    ]
                ].sort_values("test_roc_auc", ascending=False),
                hide_index=True,
                alt="Validation and chronological test classification metrics for all completed models",
                column_config={
                    "model_family": "Model family",
                    "run_label": st.column_config.TextColumn("Run", pinned=True),
                    "val_roc_auc": st.column_config.NumberColumn("Val AUC", format="%.4f"),
                    "test_accuracy": st.column_config.NumberColumn("Accuracy", format="percent"),
                    "test_balanced_accuracy": st.column_config.NumberColumn("Balanced acc", format="percent"),
                    "test_f1": st.column_config.NumberColumn("F1", format="%.4f"),
                    "test_roc_auc": st.column_config.NumberColumn("Test ROC-AUC", format="%.4f"),
                    "test_pr_auc": st.column_config.NumberColumn("Test PR-AUC", format="%.4f"),
                    "decision_label": "Status",
                },
            )

elif active_view == "Clustering (Segments)":
    log_df = load_csv_cached(str(TABLES_DIR / "clustering_iteration_log.csv"))
    audit_df = load_csv_cached(str(TABLES_DIR / "clustering_winner_audit.csv"))

    if log_df is not None:
        clust_runs = log_df.sort_values("silhouette", ascending=True).copy()
        clust_runs["run_label"] = clust_runs["run_id"].map(short_run_label)
        clust_runs["decision_label"] = clust_runs["decision"].map(clean_decision_label)

        with st.container(border=True):
            st.markdown("**Silhouette score across unsupervised clustering runs**")
            st.caption("PCA 90% (9 components) improves cluster geometry across all four model families.")
            chart_df = clust_runs[
                ["run_label", "silhouette", "davies_bouldin", "n_clusters", "min_cluster_share"]
            ].copy()
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": "3%", "right": "6%", "top": 16, "bottom": 24, "containLabel": True},
                    "dataset": {"source": chart_df},
                    "xAxis": {"type": "value", "name": "Silhouette", "min": 0.0, "max": 0.25},
                    "yAxis": {
                        "type": "category",
                        "axisLabel": {"width": 195, "overflow": "truncate"},
                    },
                    "series": [
                        {
                            "type": "bar",
                            "name": "Silhouette",
                            "encode": {
                                "x": "silhouette",
                                "y": "run_label",
                                "tooltip": ["silhouette", "davies_bouldin", "n_clusters", "min_cluster_share"],
                            },
                        }
                    ],
                },
                height=max(260, 64 + 30 * len(chart_df)),
                alt="Silhouette scores across 8 clustering runs showing GMM k=3 and K-Means k=6 on PCA 90% leading at 0.2087 and 0.2076",
            )

    if audit_df is not None:
        audit_disp = audit_df.copy()
        audit_disp["mean_max_prob"] = audit_disp["mean_max_prob"].map(
            lambda x: "-" if pd.isna(x) else f"{x:.1%}"
        )
        audit_disp["share_ge_090"] = audit_disp["share_ge_090"].map(
            lambda x: "-" if pd.isna(x) else f"{x:.1%}"
        )
        with st.container(border=True):
            st.markdown("**Champion clustering business spreads and validity**")
            st.dataframe(
                audit_disp,
                hide_index=True,
                alt="Clustering validity and post-hoc ADR and cancellation spreads across champion models",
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

    c1, c2 = st.columns(2)
    with c1.container(border=True, height="stretch"):
        show_figure(
            "linear_regression_pca_variance.png",
            "PCA cumulative explained variance across booking features",
            alt="Cumulative explained variance curve showing principal component count needed for 90 and 95 percent variance",
        )
    with c2.container(border=True, height="stretch"):
        show_figure(
            "clf_logreg_lda_separation.png",
            "Supervised 1D LDA projection separating canceled and kept bookings",
            alt="Density plot of supervised 1D LDA projection showing class overlap and discrimination threshold",
        )
