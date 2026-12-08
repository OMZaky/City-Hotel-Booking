"""Unsupervised guest segmentation and clustering explorer page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app_pages._common import (
    TABLES_DIR,
    booking_input_form,
    clean_decision_label,
    get_cached_model,
    load_csv_cached,
    short_run_label,
    show_figure,
)
from hotel_ml.config import get_outputs_dir
from hotel_ml.inference import artifact_status, predict_segment
from hotel_ml.inference.predictor import GMM_SEGMENT_LABELS, KMEANS_SEGMENT_LABELS

GMM_SHORT_LABELS: dict[int, str] = {
    0: "C0: Solo / Corp",
    1: "C1: Leisure",
    2: "C2: Advance Group",
}

st.caption(
    "Assign any booking-time profile to unsupervised K-Means (k=6) and GMM (k=3) guest segments "
    "and inspect post-hoc ADR and cancellation differences."
)

out_dir = get_outputs_dir("clustering")
km_prof = load_csv_cached(str(out_dir / "kmeans_profiles.csv"))
gmm_prof = load_csv_cached(str(out_dir / "gmm_profiles.csv"))

st.subheader("Live booking segment lookup", icon=":material/hub:")
form_col, result_col = st.columns([1.35, 1.0], gap="medium")

with form_col:
    booking_df = booking_input_form("clust")

with result_col:
    st_map = artifact_status()
    if st_map["clustering_kmeans"]["exists"] and st_map["clustering_gmm"]["exists"]:
        km_res = predict_segment(
            booking_df, method="kmeans", model=get_cached_model("clustering_kmeans")
        )
        gmm_res = predict_segment(
            booking_df, method="gmm", model=get_cached_model("clustering_gmm")
        )
        km_id = int(km_res["cluster_id"])
        gmm_id = int(gmm_res["cluster_id"])

        with st.container(border=True):
            st.markdown("**Assigned guest segments**")

            with st.container(border=True):
                st.caption("K-Means granular segment (k=6 · PCA 90%)")
                st.markdown(f"**Cluster {km_id}: {km_res['segment_name']}**")
                if km_prof is not None and (km_prof["cluster"] == km_id).any():
                    row = km_prof.loc[km_prof["cluster"] == km_id].iloc[0]
                    s1, s2, s3 = st.columns(3)
                    s1.caption(f"Hist. ADR: €{row['posthoc_mean_adr']:.2f}")
                    s2.caption(f"Cancel rate: {row['posthoc_cancel_rate']:.1%}")
                    s3.caption(f"Median lead: {row['median_lead_time']:.0f} d")

            with st.container(border=True):
                st.caption("GMM macro segment (k=3 · tied covariance)")
                st.markdown(f"**Cluster {gmm_id}: {gmm_res['segment_name']}**")
                conf = float(gmm_res["confidence"])
                badge_color = "green" if conf >= 0.85 else "blue"
                st.badge(f"{conf:.1%} posterior confidence", icon=":material/verified:", color=badge_color)

            gmm_probs_df = pd.DataFrame(
                {
                    "segment": [GMM_SHORT_LABELS[i] for i in range(len(gmm_res["probabilities"]))],
                    "full_name": [GMM_SEGMENT_LABELS[i] for i in range(len(gmm_res["probabilities"]))],
                    "probability_pct": [round(p * 100.0, 2) for p in gmm_res["probabilities"]],
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": "3%", "right": "8%", "top": 14, "bottom": 20, "containLabel": True},
                    "dataset": {"source": gmm_probs_df},
                    "xAxis": {"type": "value", "min": 0, "max": 100, "name": "%"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "GMM posterior (%)",
                            "encode": {
                                "x": "probability_pct",
                                "y": "segment",
                                "tooltip": ["full_name", "probability_pct"],
                            },
                        }
                    ],
                },
                height=190,
                alt=f"GMM posterior probabilities across 3 macro clusters, highest at {gmm_res['confidence']:.1%} for {gmm_res['segment_name']}",
            )
    else:
        st.info(
            "Clustering artifacts are missing locally. Run `python run_pipeline.py --task clustering` "
            "to enable live segment assignment.",
            icon=":material/info:",
        )

if km_prof is not None:
    st.subheader("K-Means (k=6) segment profiles", icon=":material/groups:")
    km_chart = km_prof.copy()
    km_chart["cluster_label"] = km_chart["cluster"].map(lambda c: f"Cluster {int(c)}")
    km_chart["cancel_pct"] = (km_chart["posthoc_cancel_rate"] * 100.0).round(2)

    ch1, ch2 = st.columns(2)
    with ch1:
        with st.container(border=True):
            st.markdown("**Post-hoc mean ADR by cluster**")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": "3%", "right": "4%", "top": 18, "bottom": 24, "containLabel": True},
                    "dataset": {"source": km_chart[["cluster_label", "posthoc_mean_adr"]]},
                    "xAxis": {"type": "category", "axisLabel": {"interval": 0}},
                    "yAxis": {"type": "value", "name": "Mean ADR (€)"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Mean ADR (€)",
                            "encode": {"x": "cluster_label", "y": "posthoc_mean_adr"},
                        }
                    ],
                },
                height=260,
                alt="Mean post-hoc ADR across 6 K-Means clusters ranging from 87.10 EUR in Cluster 3 to 155.97 EUR in Cluster 2",
            )
    with ch2:
        with st.container(border=True):
            st.markdown("**Post-hoc cancellation rate by cluster**")
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": "3%", "right": "4%", "top": 18, "bottom": 24, "containLabel": True},
                    "dataset": {"source": km_chart[["cluster_label", "cancel_pct"]]},
                    "xAxis": {"type": "category", "axisLabel": {"interval": 0}},
                    "yAxis": {"type": "value", "min": 0, "max": 85, "name": "Cancel rate (%)"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Cancel rate (%)",
                            "encode": {"x": "cluster_label", "y": "cancel_pct"},
                        }
                    ],
                },
                height=260,
                alt="Post-hoc cancellation rate across 6 K-Means clusters from 32.34% in Cluster 4 up to 71.00% in Cluster 3",
            )

    km_disp = km_prof.copy()
    km_disp.insert(
        1,
        "segment_name",
        km_disp["cluster"].map(lambda c: KMEANS_SEGMENT_LABELS.get(int(c), f"Segment {int(c)}")),
    )
    with st.container(border=True):
        st.dataframe(
            km_disp,
            hide_index=True,
            alt="Behavioral summary and post-hoc ADR and cancellation profiles for all 6 K-Means clusters",
            column_config={
                "cluster": st.column_config.NumberColumn("Cluster", format="%d", pinned=True),
                "segment_name": st.column_config.TextColumn("Segment name", width="medium"),
                "rows": st.column_config.NumberColumn("Rows", format="%,d"),
                "share": st.column_config.NumberColumn("Share", format="percent"),
                "median_lead_time": st.column_config.NumberColumn("Median lead", format="%.0f d"),
                "median_nights": st.column_config.NumberColumn("Median nights", format="%.0f"),
                "mean_adults": st.column_config.NumberColumn("Mean adults", format="%.2f"),
                "has_company_rate": st.column_config.NumberColumn("Company rate", format="percent"),
                "has_kids_rate": st.column_config.NumberColumn("Kids rate", format="percent"),
                "top_market_segment": "Top market segment",
                "top_customer_type": "Top customer type",
                "top_meal": "Top meal",
                "posthoc_mean_adr": st.column_config.NumberColumn("Mean ADR", format="€%.2f"),
                "posthoc_median_adr": st.column_config.NumberColumn("Median ADR", format="€%.2f"),
                "posthoc_cancel_rate": st.column_config.NumberColumn("Cancel rate", format="percent"),
            },
        )

if gmm_prof is not None:
    gmm_disp = gmm_prof.copy()
    gmm_disp.insert(
        1,
        "segment_name",
        gmm_disp["cluster"].map(lambda c: GMM_SEGMENT_LABELS.get(int(c), f"Segment {int(c)}")),
    )
    with st.container(border=True):
        st.subheader("GMM (k=3) macro segment profiles")
        st.dataframe(
            gmm_disp,
            hide_index=True,
            alt="Three macro guest segments from tied-covariance GMM with posterior confidence above 90%",
            column_config={
                "cluster": st.column_config.NumberColumn("Cluster", format="%d", pinned=True),
                "segment_name": st.column_config.TextColumn("Macro segment", width="medium"),
                "rows": st.column_config.NumberColumn("Rows", format="%,d"),
                "share": st.column_config.NumberColumn("Share", format="percent"),
                "median_lead_time": st.column_config.NumberColumn("Median lead", format="%.0f d"),
                "median_nights": st.column_config.NumberColumn("Median nights", format="%.0f"),
                "mean_adults": st.column_config.NumberColumn("Mean adults", format="%.2f"),
                "has_company_rate": st.column_config.NumberColumn("Company rate", format="percent"),
                "has_kids_rate": st.column_config.NumberColumn("Kids rate", format="percent"),
                "top_market_segment": "Top market segment",
                "top_customer_type": "Top customer type",
                "top_meal": "Top meal",
                "posthoc_mean_adr": st.column_config.NumberColumn("Mean ADR", format="€%.2f"),
                "posthoc_median_adr": st.column_config.NumberColumn("Median ADR", format="€%.2f"),
                "posthoc_cancel_rate": st.column_config.NumberColumn("Cancel rate", format="percent"),
                "mean_max_prob": st.column_config.NumberColumn("Mean confidence", format="percent"),
            },
        )

audit_df = load_csv_cached(str(TABLES_DIR / "clustering_winner_audit.csv"))
log_df = load_csv_cached(str(TABLES_DIR / "clustering_iteration_log.csv"))
if audit_df is not None:
    disp_audit = audit_df.copy()
    disp_audit["mean_max_prob"] = disp_audit["mean_max_prob"].map(
        lambda x: f"{x:.1%}" if pd.notna(x) else "-"
    )
    disp_audit["share_ge_090"] = disp_audit["share_ge_090"].map(
        lambda x: f"{x:.1%}" if pd.notna(x) else "-"
    )
    with st.container(border=True):
        st.subheader("Clustering champion comparison (PCA 90%, 9 components)")
        st.dataframe(
            disp_audit,
            hide_index=True,
            alt="Internal cluster validity metrics and post-hoc business spreads across champion clustering models",
            column_config={
                "model": st.column_config.TextColumn("Model", pinned=True),
                "n_clusters": st.column_config.NumberColumn("Clusters", format="%d"),
                "min_cluster_share": st.column_config.NumberColumn("Smallest share", format="percent"),
                "silhouette": st.column_config.NumberColumn("Silhouette", format="%.4f"),
                "davies_bouldin": st.column_config.NumberColumn("Davies-Bouldin", format="%.4f"),
                "calinski_harabasz": st.column_config.NumberColumn("Calinski-Harabasz", format="%,.1f"),
                "adr_spread_eur": st.column_config.NumberColumn("ADR spread", format="€%.2f"),
                "cancel_spread_pp": st.column_config.NumberColumn("Cancel spread", format="%.2f pp"),
                "ari_vs_kmeans": st.column_config.NumberColumn("ARI vs K-Means", format="%.4f"),
                "ari_vs_gmm": st.column_config.NumberColumn("ARI vs GMM", format="%.4f"),
                "mean_max_prob": "Mean confidence",
                "share_ge_090": "Rows >= 90% prob",
            },
        )

if log_df is not None:
    disp_log = log_df.copy()
    disp_log["run_label"] = disp_log["run_id"].map(short_run_label)
    disp_log["decision_label"] = disp_log["decision"].map(clean_decision_label)
    with st.expander("All clustering runs (K-Means, Agglomerative, GMM, e-means)", icon=":material/table_chart:"):
        st.dataframe(
            disp_log[
                [
                    "model_family",
                    "run_label",
                    "sample_rows",
                    "n_clusters",
                    "min_cluster_share",
                    "silhouette",
                    "davies_bouldin",
                    "calinski_harabasz",
                    "fit_sec",
                    "decision_label",
                    "change_summary",
                ]
            ],
            hide_index=True,
            alt="Full baseline and tuned iteration log across all four clustering algorithms",
            column_config={
                "model_family": "Model family",
                "run_label": st.column_config.TextColumn("Run", pinned=True),
                "sample_rows": st.column_config.NumberColumn("Rows", format="%,d"),
                "n_clusters": st.column_config.NumberColumn("Clusters", format="%d"),
                "min_cluster_share": st.column_config.NumberColumn("Min share", format="percent"),
                "silhouette": st.column_config.NumberColumn("Silhouette", format="%.4f"),
                "davies_bouldin": st.column_config.NumberColumn("Davies-Bouldin", format="%.4f"),
                "calinski_harabasz": st.column_config.NumberColumn("Calinski-Harabasz", format="%,.1f"),
                "fit_sec": st.column_config.NumberColumn("Fit time", format="%.2f s"),
                "decision_label": "Status",
                "change_summary": st.column_config.TextColumn("Experiment details", width="large"),
            },
        )

fig_a, fig_b = st.columns(2)
with fig_a:
    with st.container(border=True, height="stretch"):
        show_figure(
            "clust_kmeans_pca2d.png",
            "K-Means 2D PCA cluster projection",
            alt="Two-dimensional PCA projection illustrating geometric separation across the 6 K-Means segments",
        )
with fig_b:
    with st.container(border=True, height="stretch"):
        show_figure(
            "clust_agg_dendrogram.png",
            "Agglomerative Ward dendrogram (5,000 stratified bookings)",
            alt="Hierarchical Ward linkage dendrogram confirming natural separation into 3 macro and 6 granular groups",
        )
