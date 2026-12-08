"""Unsupervised guest segmentation and clustering explorer backed by selectable models."""

from __future__ import annotations

from typing import Literal

import pandas as pd
import streamlit as st

from common import (
    TABLES_DIR,
    booking_input_form,
    clean_decision_label,
    format_model_option,
    get_cached_model,
    load_csv_cached,
    render_train_missing_button,
    short_run_label,
    show_figure,
)
from hotel_ml.config import get_outputs_dir
from hotel_ml.inference import all_artifact_status, get_segment_label, predict_segment
from hotel_ml.registry import get_model_metrics, get_model_spec, load_gui_selection

st.caption(
    "Assign any booking-time profile to unsupervised guest segments using your chosen clustering "
    "models and inspect post-hoc ADR and cancellation spreads."
)

selection = load_gui_selection()
champ_id = selection["champions"]["clustering"]
displayed_ids = selection["displayed_models"]["clustering"]
spec_by_id = {s["model_id"]: s for s in all_artifact_status(task="clustering")}
out_dir = get_outputs_dir("clustering")

st.subheader("Live booking segment lookup", icon=":material/hub:")
form_col, result_col = st.columns([1.35, 1.0], gap="medium")

with form_col:
    booking_df = booking_input_form("clust")

default_idx = displayed_ids.index(champ_id) if champ_id in displayed_ids else 0
with result_col.container(border=True):
    st.markdown("**Active clustering model**")
    chosen_raw = st.selectbox(
        "Primary clustering model",
        displayed_ids,
        index=default_idx,
        format_func=lambda mid: format_model_option(get_model_spec("clustering", mid), champ_id),
        key="clust_primary_model",
    )
    primary_id = chosen_raw if isinstance(chosen_raw, str) else champ_id
    primary_spec = get_model_spec("clustering", primary_id)
    st.caption(primary_spec.description)

    other_ids = [mid for mid in displayed_ids if mid != primary_id]
    secondary_options = ["None", *other_ids]
    default_sec = "gmm" if "gmm" in other_ids else ("kmeans" if "kmeans" in other_ids else "None")
    sec_raw = st.selectbox(
        "Secondary comparison model",
        secondary_options,
        index=secondary_options.index(default_sec),
        format_func=lambda mid: "None" if mid == "None" else get_model_spec("clustering", mid).display_name,
        key="clust_secondary_model",
    )
    secondary_id = sec_raw if isinstance(sec_raw, str) and sec_raw != "None" else None

    primary_prof = load_csv_cached(str(out_dir / f"{primary_id}_profiles.csv"))

    if not spec_by_id.get(primary_id, {}).get("exists", False):
        render_train_missing_button("clustering", primary_id, primary_spec.display_name, "train_clust_primary")
    else:
        res_primary = predict_segment(
            booking_df, model_id=primary_id, model=get_cached_model(primary_id, task="clustering")
        )
        cid = int(res_primary["cluster_id"])
        metrics = get_model_metrics("clustering", primary_id)
        sil_val = metrics.get("silhouette")
        with st.container(border=True):
            st.caption(
                f"{primary_spec.display_name}"
                + (f" · Silhouette {sil_val:.4f}" if sil_val is not None else "")
            )
            st.markdown(f"**Cluster {cid}: {res_primary['segment_name']}**")
            if primary_prof is not None and (primary_prof["cluster"] == cid).any():
                row = primary_prof.loc[primary_prof["cluster"] == cid].iloc[0]
                s1, s2, s3 = st.columns(3)
                s1.caption(f"Hist. ADR: €{row['posthoc_mean_adr']:.2f}")
                s2.caption(f"Cancel rate: {row['posthoc_cancel_rate']:.1%}")
                s3.caption(f"Median lead: {row['median_lead_time']:.0f} d")

        if "probabilities" in res_primary:
            conf = float(res_primary["confidence"])
            badge_color: Literal["green", "blue"] = "green" if conf >= 0.85 else "blue"
            st.badge(f"{conf:.1%} posterior confidence", icon=":material/verified:", color=badge_color)

            probs_df = pd.DataFrame(
                {
                    "segment": [f"Cluster {i}" for i in range(len(res_primary["probabilities"]))],
                    "full_name": [
                        get_segment_label(primary_id, i) for i in range(len(res_primary["probabilities"]))
                    ],
                    "probability_pct": [round(p * 100.0, 2) for p in res_primary["probabilities"]],
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": "3%", "right": "8%", "top": 14, "bottom": 20, "containLabel": True},
                    "dataset": {"source": probs_df},
                    "xAxis": {"type": "value", "min": 0, "max": 100, "name": "%"},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Posterior (%)",
                            "encode": {
                                "x": "probability_pct",
                                "y": "segment",
                                "tooltip": ["full_name", "probability_pct"],
                            },
                        }
                    ],
                },
                height=180,
                alt=f"Posterior membership probabilities for {primary_spec.display_name}",
            )

    if secondary_id is not None:
        sec_spec = get_model_spec("clustering", secondary_id)
        if not spec_by_id.get(secondary_id, {}).get("exists", False):
            render_train_missing_button("clustering", secondary_id, sec_spec.display_name, "train_clust_sec")
        else:
            res_sec = predict_segment(
                booking_df, model_id=secondary_id, model=get_cached_model(secondary_id, task="clustering")
            )
            with st.container(border=True):
                st.caption(f"Comparison · {sec_spec.display_name}")
                st.markdown(f"**Cluster {int(res_sec['cluster_id'])}: {res_sec['segment_name']}**")
                if "confidence" in res_sec:
                    conf_s = float(res_sec["confidence"])
                    badge_s: Literal["green", "blue"] = "green" if conf_s >= 0.85 else "blue"
                    st.badge(f"{conf_s:.1%} posterior confidence", icon=":material/verified:", color=badge_s)

# Segment profile charts and table for the selected primary model
if primary_prof is not None:
    st.subheader(f"{primary_spec.display_name} segment profiles", icon=":material/groups:")
    prof_chart = primary_prof.copy()
    prof_chart["cluster_label"] = prof_chart["cluster"].map(lambda c: f"Cluster {int(c)}")
    prof_chart["cancel_pct"] = (prof_chart["posthoc_cancel_rate"] * 100.0).round(2)

    ch1, ch2 = st.columns(2)
    with ch1.container(border=True):
        st.markdown("**Post-hoc mean ADR by cluster**")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": "3%", "right": "4%", "top": 18, "bottom": 24, "containLabel": True},
                "dataset": {"source": prof_chart[["cluster_label", "posthoc_mean_adr"]]},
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
            alt=f"Mean post-hoc ADR by cluster for {primary_spec.display_name}",
        )
    with ch2.container(border=True):
        st.markdown("**Post-hoc cancellation rate by cluster**")
        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": "3%", "right": "4%", "top": 18, "bottom": 24, "containLabel": True},
                "dataset": {"source": prof_chart[["cluster_label", "cancel_pct"]]},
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
            alt=f"Post-hoc cancellation rate by cluster for {primary_spec.display_name}",
        )

    prof_disp = primary_prof.copy()
    prof_disp.insert(
        1,
        "segment_name",
        prof_disp["cluster"].map(lambda c: get_segment_label(primary_id, int(c))),
    )
    col_cfg: dict[str, object] = {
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
        "mean_max_prob": st.column_config.NumberColumn("Mean confidence", format="percent"),
    }
    with st.container(border=True):
        st.dataframe(
            prof_disp,
            hide_index=True,
            alt=f"Behavioral and post-hoc profile summary for {primary_spec.display_name}",
            column_config=col_cfg,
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
        st.subheader("Clustering model comparison audit (PCA 90%, 9 components)")
        st.dataframe(
            disp_audit,
            hide_index=True,
            alt="Internal cluster validity metrics and post-hoc business spreads across clustering algorithms",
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
with fig_a.container(border=True, height="stretch"):
    show_figure(
        "clust_kmeans_pca2d.png",
        "K-Means 2D PCA cluster projection",
        alt="Two-dimensional PCA projection illustrating geometric separation across the 6 K-Means segments",
    )
with fig_b.container(border=True, height="stretch"):
    show_figure(
        "clust_agg_dendrogram.png",
        "Agglomerative Ward dendrogram (5,000 stratified bookings)",
        alt="Hierarchical Ward linkage dendrogram confirming natural separation into 3 macro and 6 granular groups",
    )
