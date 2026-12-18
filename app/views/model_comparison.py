import pandas as pd
import streamlit as st

from common import (
    CLF_METRIC_COLUMNS,
    TABLES_DIR,
    classification_summary,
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


def _default_families(task, available):
    reg_fams = set()
    for s in get_models(task):
        reg_fams.add(s.model_family)

    matched = []
    for f in available:
        if f in reg_fams:
            matched.append(f)
    return matched or available


def _status_labels(df, champ_run_id):
    labels = []
    for _, r in df.iterrows():
        if r["run_id"] == champ_run_id:
            labels.append("Champion")
        else:
            labels.append(clean_decision_label(r["decision"]))
    return labels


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
    clf_df = classification_summary()
    scored = clf_df[clf_df["roc_auc"].notna()].copy()
    if scored.empty:
        st.info(
            "No classification metrics yet. Run `python run_pipeline.py --task classification --models all`.",
            icon=":material/info:",
        )
    else:
        champ_spec = get_champion("classification")
        with st.container(border=True):
            st.markdown("**Test ROC-AUC of the 5 classifiers in `src/hotel_ml/classification`**")
            st.caption(
                f"Each model is trained on `final_train` (2015-2016) and scored on `test` (2017). "
                f"Champion: {champ_spec.display_name}."
            )
            bar_chart(
                scored.sort_values("roc_auc")[["model", "roc_auc", "pr_auc", "f1", "balanced_accuracy"]],
                x="roc_auc",
                y="model",
                horizontal=True,
                x_name="Test ROC-AUC",
                x_range=(0.5, 0.8),
                tooltip=["roc_auc", "pr_auc", "f1", "balanced_accuracy"],
                height=max(240, 64 + 34 * len(scored)),
                alt="Test ROC-AUC for each classification model in src",
            )

        with st.container(border=True):
            st.markdown("**Test metrics at the 0.5 cutoff**")
            st.dataframe(
                scored.sort_values("roc_auc", ascending=False)[
                    ["model", "status", "roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "precision", "recall", "f1"]
                ],
                hide_index=True,
                alt="Test metrics for each classification model in src",
                column_config=CLF_METRIC_COLUMNS,
            )
            st.caption(
                "XGBoost weights canceled bookings 3x (`scale_pos_weight=3`), so at the 0.5 cutoff it flags many more "
                "cancellations: high recall, lower accuracy. ROC-AUC compares models independently of the cutoff."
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
    dr_summary = pd.DataFrame([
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
    ])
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
