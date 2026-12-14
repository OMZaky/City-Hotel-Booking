import pandas as pd
import streamlit as st

from common import (
    bar_chart,
    booking_input_form,
    load_csv_cached,
    select_model,
    show_figure,
)
from hotel_ml.config import get_outputs_dir
from hotel_ml.inference import get_segment_label, predict_segment
from hotel_ml.registry import get_model_metrics


def _cluster_tag(c):
    return f"Cluster {int(c)}"


st.caption("Assign a booking to a guest cluster and explore segment profiles.")

out_dir = get_outputs_dir("clustering")

st.subheader("Live booking segment lookup", icon=":material/hub:")
form_col, result_col = st.columns([1.35, 1.0], gap="medium")

with form_col:
    booking_df = booking_input_form("clust")

with result_col.container(border=True):
    st.markdown("**Active clustering model**")
    spec, model = select_model("clustering", "Clustering model", key="clust_selected_model")
    prof_df = load_csv_cached(str(out_dir / f"{spec.model_id}_profiles.csv"))

    if model is not None:
        res = predict_segment(booking_df, model_id=spec.model_id, model=model)
        cid = int(res["cluster_id"])
        sil_val = get_model_metrics("clustering", spec.model_id).get("silhouette")
        caption_txt = spec.display_name
        if sil_val is not None:
            caption_txt = f"{spec.display_name} · Silhouette {sil_val:.4f}"

        with st.container(border=True):
            st.caption(caption_txt)
            st.markdown(f"**Cluster {cid}: {res['segment_name']}**")
            if prof_df is not None and (prof_df["cluster"] == cid).any():
                row = prof_df.loc[prof_df["cluster"] == cid].iloc[0]
                s1, s2, s3 = st.columns(3)
                s1.caption(f"Hist. ADR: €{row['posthoc_mean_adr']:.2f}")
                s2.caption(f"Cancel rate: {row['posthoc_cancel_rate']:.1%}")
                s3.caption(f"Median lead: {row['median_lead_time']:.0f} d")

        if "probabilities" in res:
            conf = float(res["confidence"])
            if conf >= 0.85:
                st.badge(f"{conf:.1%} posterior confidence", icon=":material/verified:", color="green")
            else:
                st.badge(f"{conf:.1%} posterior confidence", icon=":material/verified:", color="blue")

            segments, full_names, pct_vals = [], [], []
            for i, p in enumerate(res["probabilities"]):
                segments.append(f"Cluster {i}")
                full_names.append(get_segment_label(spec.model_id, i))
                pct_vals.append(round(p * 100.0, 2))

            probs_df = pd.DataFrame({
                "segment": segments,
                "full_name": full_names,
                "probability_pct": pct_vals,
            })
            bar_chart(
                probs_df,
                x="probability_pct",
                y="segment",
                horizontal=True,
                x_name="%",
                x_range=(0, 100),
                tooltip=["full_name", "probability_pct"],
                height=190,
                alt=f"Posterior membership probabilities for {spec.display_name}",
            )

if prof_df is not None:
    st.subheader(f"{spec.display_name} segment profiles", icon=":material/groups:")
    prof_chart = prof_df.copy()
    prof_chart["cluster_label"] = prof_chart["cluster"].map(_cluster_tag)
    prof_chart["cancel_pct"] = (prof_chart["posthoc_cancel_rate"] * 100.0).round(2)

    ch1, ch2 = st.columns(2)
    with ch1.container(border=True):
        st.markdown("**Post-hoc mean ADR by cluster**")
        bar_chart(
            prof_chart[["cluster_label", "posthoc_mean_adr"]],
            x="cluster_label",
            y="posthoc_mean_adr",
            y_name="Mean ADR (€)",
            height=260,
            alt=f"Mean post-hoc ADR by cluster for {spec.display_name}",
        )
    with ch2.container(border=True):
        st.markdown("**Post-hoc cancellation rate by cluster**")
        bar_chart(
            prof_chart[["cluster_label", "cancel_pct"]],
            x="cluster_label",
            y="cancel_pct",
            y_name="Cancel rate (%)",
            y_range=(0, 85),
            height=260,
            alt=f"Post-hoc cancellation rate by cluster for {spec.display_name}",
        )

    prof_disp = prof_df.copy()
    seg_names = []
    for c in prof_disp["cluster"]:
        seg_names.append(get_segment_label(spec.model_id, int(c)))
    prof_disp.insert(1, "segment_name", seg_names)

    with st.container(border=True):
        st.dataframe(
            prof_disp,
            hide_index=True,
            alt=f"Behavioral and post-hoc profile summary for {spec.display_name}",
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
                "mean_max_prob": st.column_config.NumberColumn("Mean confidence", format="percent"),
            },
        )

fig_a, fig_b = st.columns(2)
with fig_a.container(border=True, height="stretch"):
    show_figure(
        "clust_kmeans_pca2d.png",
        "K-Means 2D PCA cluster projection",
        alt="2D PCA projection showing separation across the 6 K-Means segments",
    )
with fig_b.container(border=True, height="stretch"):
    show_figure(
        "clust_agg_dendrogram.png",
        "Agglomerative Ward dendrogram (5,000 stratified bookings)",
        alt="Ward linkage dendrogram showing separation into 3 macro and 6 granular groups",
    )
