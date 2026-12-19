import streamlit as st

from common import (
    CLF_METRIC_COLUMNS,
    TABLES_DIR,
    bar_chart,
    classification_summary,
    clustering_summary,
    load_csv_cached,
    regression_summary,
    show_figure,
)
from hotel_ml.registry import get_champion

st.caption("Compare unified model runs across regression, classification, clustering, and PCA versus LDA.")

view = st.segmented_control(
    "Evaluation view",
    ["Regression (ADR)", "Classification (IsCanceled)", "Clustering (Segments)", "PCA and LDA"],
    default="Regression (ADR)",
    required=True,
    key="comparison_view",
)
active_view = view or "Regression (ADR)"

if active_view == "Regression (ADR)":
    reg_df = regression_summary(include_params=False)
    scored_reg = reg_df[reg_df["r2"].notna()].copy()
    if scored_reg.empty:
        st.info(
            "No regression metrics yet. Run `python run_pipeline.py --task regression --models all`.",
            icon=":material/info:",
        )
    else:
        champ_spec = get_champion("regression")
        with st.container(border=True):
            st.markdown("**Test R2 across the 5 regression models in `src/hotel_ml/regression`**")
            st.caption(
                f"Each model is trained and scored on the team's 85/15 GroupShuffleSplit (`H2.csv`). "
                f"Champion: {champ_spec.display_name}."
            )
            bar_chart(
                scored_reg.sort_values("r2")[["model", "r2", "rmse", "mae"]],
                x="r2",
                y="model",
                horizontal=True,
                x_name="Test R2",
                x_range=(0.5, 0.95),
                tooltip=["r2", "rmse", "mae"],
                height=max(240, 64 + 34 * len(scored_reg)),
                alt="Test R2 scores across the 5 regression models in src",
            )

        with st.container(border=True):
            st.markdown("**Regression metrics (85/15 GroupShuffleSplit)**")
            st.dataframe(
                scored_reg.sort_values("r2", ascending=False)[
                    ["model", "status", "r2", "rmse", "mae", "features"]
                ],
                hide_index=True,
                alt="Test metrics for the 5 regression models in src",
                column_config={
                    "model": st.column_config.TextColumn("Model", pinned=True),
                    "status": "Status",
                    "r2": st.column_config.NumberColumn("Test R2", format="%.4f"),
                    "rmse": st.column_config.NumberColumn("Test RMSE", format="€%.2f"),
                    "mae": st.column_config.NumberColumn("Test MAE", format="€%.2f"),
                    "features": st.column_config.TextColumn("Feature set", width="large"),
                },
            )

elif active_view == "Classification (IsCanceled)":
    clf_df = classification_summary(include_params=False)
    scored = clf_df[clf_df["roc_auc"].notna()].copy()
    if scored.empty:
        st.info(
            "No classification metrics yet. Run `python run_pipeline.py --task classification --models all`.",
            icon=":material/info:",
        )
    else:
        champ_spec = get_champion("classification")
        with st.container(border=True):
            st.markdown("**Test ROC-AUC of the 6 classifiers in `src/hotel_ml/classification`**")
            st.caption(
                f"Each model is trained and scored on the team's 85/15 GroupShuffleSplit (`data/raw/H2.csv`). "
                f"Champion: {champ_spec.display_name}."
            )
            bar_chart(
                scored.sort_values("roc_auc")[["model", "roc_auc", "pr_auc", "f1", "balanced_accuracy"]],
                x="roc_auc",
                y="model",
                horizontal=True,
                x_name="Test ROC-AUC",
                x_range=(0.5, 0.85),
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
    clust_df = clustering_summary(include_params=False)
    scored_clust = clust_df[clust_df["silhouette"].notna()].copy()
    if scored_clust.empty:
        st.info(
            "No clustering metrics yet. Run `python run_pipeline.py --task clustering --models all`.",
            icon=":material/info:",
        )
    else:
        champ_spec = get_champion("clustering")
        with st.container(border=True):
            st.markdown("**Silhouette score across the clustering models in `src/hotel_ml/clustering`**")
            st.caption(
                f"Fit on `final_train.csv` using `LeadTime`, `Adults`, and `Children` (Agglomerative uses a 2,000-row sample). "
                f"Champion: {champ_spec.display_name}."
            )
            bar_chart(
                scored_clust.sort_values("silhouette")[["model", "silhouette", "davies_bouldin", "n_clusters"]],
                x="silhouette",
                y="model",
                horizontal=True,
                x_name="Silhouette",
                x_range=(0.0, 0.75),
                tooltip=["silhouette", "davies_bouldin", "n_clusters"],
                height=max(220, 64 + 38 * len(scored_clust)),
                alt="Silhouette scores for the current clustering models",
            )

        with st.container(border=True):
            st.markdown("**Clustering metrics and post-hoc segment spreads**")
            st.dataframe(
                scored_clust.sort_values("silhouette", ascending=False)[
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
                alt="Internal validity and post-hoc segment spreads for clustering models",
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

else:
    dr_df = load_csv_cached(str(TABLES_DIR / "dr_comparison.csv"))
    with st.container(border=True):
        st.markdown("**Dimensionality reduction synthesis across tasks**")
        st.caption("Measured on the current 85/15 GroupShuffleSplit datasets (PCA 95% and supervised 1D LDA).")
        if dr_df is not None:
            st.dataframe(
                dr_df,
                hide_index=True,
                alt="PCA and LDA comparison measured on the current unified splits",
                column_config={
                    "task": st.column_config.TextColumn("Task and model", pinned=True),
                    "without_dr": "Original features",
                    "with_pca": "PCA reduced",
                    "with_lda": "Supervised LDA",
                    "takeaway": "Takeaway",
                },
            )
        else:
            st.info("Missing `dr_comparison.csv`. Run `python -m hotel_ml.app_assets`.", icon=":material/info:")

    c1, c2 = st.columns(2)
    with c1.container(border=True, height="stretch"):
        show_figure(
            "dr_pca_variance.png",
            "PCA cumulative explained variance (regression 85% train split)",
            alt="Cumulative explained variance curve showing PCs needed for 90 and 95 percent variance",
        )
    with c2.container(border=True, height="stretch"):
        show_figure(
            "dr_lda_separation.png",
            "Supervised 1D LDA projection separating canceled and kept bookings",
            alt="Density plot of supervised 1D LDA projection on the 85/15 classification test split",
        )
