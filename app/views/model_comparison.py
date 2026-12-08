"""Model comparison across regression, classification, clustering, and PCA/LDA."""

import pandas as pd
import streamlit as st

from common import (
    TABLES_DIR,
    bar_chart,
    clean_decision_label,
    load_csv_cached,
    short_run_label,
    show_clustering_audit,
    show_figure,
)
from hotel_ml.registry import get_champion, get_models

st.caption("Compare chronological runs across regression, classification, clustering, and PCA versus LDA.")

view = st.segmented_control(
    "Evaluation view",
    ["Regression (ADR)", "Classification (IsCanceled)", "Clustering (Segments)", "PCA and LDA"],
    default="Regression (ADR)",
    required=True,
    key="comparison_view",
)
active_view = view or "Regression (ADR)"


def _default_families(task: str, available: list[str]) -> list[str]:
    reg_fams = {s.model_family for s in get_models(task)}
    matched = [f for f in available if f in reg_fams]
    return matched or available


def _status_labels(df: pd.DataFrame, champ_run_id: str) -> pd.Series:
    return df.apply(
        lambda r: "Champion" if r["run_id"] == champ_run_id else clean_decision_label(r["decision"]),
        axis=1,
    )


if active_view == "Regression (ADR)":
    reg_df = load_csv_cached(str(TABLES_DIR / "regression_iteration_log.csv"))
    if reg_df is None:
        st.info("Regression iteration log not found.", icon=":material/info:")
    else:
        valid_reg = reg_df[
            reg_df["status"].isin(["completed_local", "completed_colab"]) & reg_df["test_r2"].notna()
        ].copy()
        avail_fams = valid_reg["model_family"].dropna().unique().tolist()
        picked = st.pills(
            "Model families shown",
            avail_fams,
            default=_default_families("regression", avail_fams),
            selection_mode="multi",
            key="cmp_reg_families",
        )
        done_reg = valid_reg[valid_reg["model_family"].isin(picked or avail_fams)].sort_values("test_r2").copy()
        champ_spec = get_champion("regression")
        done_reg["run_label"] = done_reg["run_id"].map(short_run_label)
        done_reg["decision_label"] = _status_labels(done_reg, champ_spec.log_run_id)

        with st.container(border=True):
            st.markdown("**Test R2 across selected regression runs**")
            st.caption(f"Active champion: {champ_spec.display_name}.")
            bar_chart(
                done_reg[["run_label", "test_r2", "test_rmse", "test_mae"]],
                x="test_r2",
                y="run_label",
                horizontal=True,
                x_name="Test R2",
                x_range=(0.25, 0.80),
                tooltip=["test_r2", "test_rmse", "test_mae"],
                height=max(240, 64 + 30 * len(done_reg)),
                alt="Chronological test R2 scores across selected regression runs",
            )

        with st.container(border=True):
            st.markdown("**Regression run ledger**")
            st.dataframe(
                done_reg[
                    ["model_family", "run_label", "val_rmse", "val_r2", "test_mae", "test_rmse", "test_r2", "decision_label"]
                ].sort_values("test_r2", ascending=False),
                hide_index=True,
                alt="Validation and test metrics for selected ADR regression runs",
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
        avail_fams = clf_df[clf_df["test_roc_auc"].notna()]["model_family"].dropna().unique().tolist()
        picked = st.pills(
            "Model families shown",
            avail_fams,
            default=_default_families("classification", avail_fams),
            selection_mode="multi",
            key="cmp_clf_families",
        )
        show_diag = st.toggle("Include validation-threshold diagnostics", value=False, key="clf_cmp_diag")

        mask = clf_df["test_roc_auc"].notna() & clf_df["model_family"].isin(picked or avail_fams)
        if not show_diag:
            mask = mask & (clf_df["decision"] != "diagnostic")

        done_clf = clf_df[mask].sort_values("test_roc_auc").copy()
        champ_spec = get_champion("classification")
        done_clf["run_label"] = done_clf["run_id"].map(short_run_label)
        done_clf["decision_label"] = _status_labels(done_clf, champ_spec.log_run_id)

        with st.container(border=True):
            st.markdown("**Test ROC-AUC across selected classification runs**")
            st.caption(f"Active champion: {champ_spec.display_name}.")
            bar_chart(
                done_clf[["run_label", "test_roc_auc", "test_pr_auc", "test_f1", "test_balanced_accuracy"]],
                x="test_roc_auc",
                y="run_label",
                horizontal=True,
                x_name="Test ROC-AUC",
                x_range=(0.55, 0.80),
                tooltip=["test_roc_auc", "test_pr_auc", "test_f1", "test_balanced_accuracy"],
                height=max(260, 64 + 28 * len(done_clf)),
                alt="Chronological test ROC-AUC scores across selected classification runs",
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
                alt="Validation and test metrics for selected classification models",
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
        avail_fams = log_df["model_family"].dropna().unique().tolist()
        picked = st.pills(
            "Algorithms shown",
            avail_fams,
            default=avail_fams,
            selection_mode="multi",
            key="cmp_clust_families",
        )
        clust_runs = log_df[log_df["model_family"].isin(picked or avail_fams)].sort_values("silhouette").copy()
        champ_spec = get_champion("clustering")
        clust_runs["run_label"] = clust_runs["run_id"].map(short_run_label)
        clust_runs["decision_label"] = _status_labels(clust_runs, champ_spec.log_run_id)

        with st.container(border=True):
            st.markdown("**Silhouette score across selected clustering runs**")
            st.caption(f"Active champion: {champ_spec.display_name}.")
            bar_chart(
                clust_runs[["run_label", "silhouette", "davies_bouldin", "n_clusters", "min_cluster_share"]],
                x="silhouette",
                y="run_label",
                horizontal=True,
                x_name="Silhouette",
                x_range=(0.0, 0.25),
                tooltip=["silhouette", "davies_bouldin", "n_clusters", "min_cluster_share"],
                height=max(240, 64 + 32 * len(clust_runs)),
                alt="Silhouette scores across selected clustering runs",
            )

        with st.container(border=True):
            st.markdown("**Clustering run ledger**")
            st.dataframe(
                clust_runs[
                    [
                        "model_family",
                        "run_label",
                        "sample_rows",
                        "n_clusters",
                        "min_cluster_share",
                        "silhouette",
                        "davies_bouldin",
                        "calinski_harabasz",
                        "decision_label",
                    ]
                ].sort_values("silhouette", ascending=False),
                hide_index=True,
                alt="Unsupervised evaluation metrics across selected clustering experiments",
                column_config={
                    "model_family": "Algorithm",
                    "run_label": st.column_config.TextColumn("Run", pinned=True),
                    "sample_rows": st.column_config.NumberColumn("Rows", format="%,d"),
                    "n_clusters": st.column_config.NumberColumn("k", format="%d"),
                    "min_cluster_share": st.column_config.NumberColumn("Min share", format="percent"),
                    "silhouette": st.column_config.NumberColumn("Silhouette", format="%.4f"),
                    "davies_bouldin": st.column_config.NumberColumn("Davies-Bouldin", format="%.4f"),
                    "calinski_harabasz": st.column_config.NumberColumn("Calinski-Harabasz", format="%,.1f"),
                    "decision_label": "Status",
                },
            )

    if audit_df is not None:
        with st.container(border=True):
            st.markdown("**Post-hoc ADR and cancellation spreads (PCA 90%)**")
            show_clustering_audit(
                audit_df,
                alt="Comparison of clustering quality indices and post-hoc ADR and cancellation differences",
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
            alt="PCA and LDA comparison across regression, classification, and clustering",
            column_config={
                "task": st.column_config.TextColumn("Task and model", pinned=True),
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
            alt="Cumulative explained variance curve showing PCs needed for 90 and 95 percent variance",
        )
    with c2.container(border=True, height="stretch"):
        show_figure(
            "clf_logreg_lda_separation.png",
            "Supervised 1D LDA projection separating canceled and kept bookings",
            alt="Density plot of supervised 1D LDA projection showing class overlap",
        )
