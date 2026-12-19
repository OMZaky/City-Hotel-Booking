import streamlit as st

from common import CLF_PREP, booking_input_form, select_model, show_figure
from hotel_ml.inference import predict_cancellation
from hotel_ml.registry import get_model_metrics

st.caption("Estimate booking cancellation risk using any registered classifier and an adjustable cutoff.")

form_col, result_col = st.columns([1.35, 1.0], gap="medium")

with form_col:
    booking_df = booking_input_form("clf")

with result_col.container(border=True):
    st.markdown("**Scoring settings and risk forecast**")
    spec, model = select_model("classification", "Classification model", key="clf_selected_model")
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.01, key="clf_threshold")

    if model is not None:
        res = predict_cancellation(booking_df, threshold=threshold, model_id=spec.model_id, model=model)
        prob_pct = round(res["probability"] * 100.0, 1)

        band = res["risk_band"]
        if res["prediction"] == 1:
            st.badge(
                f"Predicted: Cancel ({prob_pct:.1f}% >= {threshold:.0%} cutoff)",
                icon=":material/warning:",
                color="red",
            )
        else:
            st.badge(
                f"Predicted: Not canceled ({prob_pct:.1f}% < {threshold:.0%} cutoff)",
                icon=":material/check_circle:",
                color="green",
            )

        st.echarts_chart(
            {
                "series": [
                    {
                        "type": "gauge",
                        "center": ["50%", "58%"],
                        "radius": "92%",
                        "startAngle": 200,
                        "endAngle": -20,
                        "min": 0,
                        "max": 100,
                        "progress": {"show": True, "width": 14},
                        "axisLine": {"lineStyle": {"width": 14}},
                        "pointer": {"show": True, "length": "52%"},
                        "axisTick": {"show": False},
                        "splitLine": {"length": 8},
                        "title": {"offsetCenter": [0, "26%"], "fontSize": 13},
                        "detail": {
                            "valueAnimation": True,
                            "formatter": "{value}%",
                            "fontSize": 22,
                            "offsetCenter": [0, "56%"],
                        },
                        "data": [{"value": prob_pct, "name": "Cancel probability"}],
                    }
                ]
            },
            height=250,
            alt=f"Predicted cancellation probability is {prob_pct:.1f}% ({band}), classified as {res['label']}",
        )

        metrics = get_model_metrics("classification", spec.model_id)
        roc_val = metrics.get("roc_auc")
        pr_val = metrics.get("pr_auc")
        bal_acc = metrics.get("balanced_accuracy")

        if pr_val is not None:
            sub_delta = f"PR-AUC {pr_val:.4f}"
        elif bal_acc is not None:
            sub_delta = f"BalAcc {bal_acc:.1%}"
        else:
            sub_delta = spec.model_family

        if res["prediction"] == 1:
            pred_label = "Cancel"
        else:
            pred_label = "Not canceled"

        if roc_val is not None:
            roc_text = f"{roc_val:.4f}"
        else:
            roc_text = "n/a"

        m1, m2 = st.columns(2)
        m1.metric(
            "Prediction",
            pred_label,
            delta=f"Cutoff {threshold:.0%}",
            delta_color="off",
            border=True,
            height="stretch",
        )
        m2.metric(
            "Test ROC-AUC",
            roc_text,
            delta=sub_delta,
            delta_color="off",
            border=True,
            height="stretch",
        )

with st.expander("Approved 18-column input preview", icon=":material/table_chart:"):
    st.dataframe(booking_df, hide_index=True, alt="Validated 18-column booking feature row")
    st.caption(f"{spec.display_name} preprocessing: {CLF_PREP[spec.model_id]}. Columns it does not use are ignored.")

st.markdown(f"**How {spec.display_name} did on the 85/15 GroupShuffleSplit test set**")
fig_a, fig_b = st.columns([1, 1.6])
with fig_a.container(border=True, height="stretch"):
    show_figure(
        f"clf_{spec.model_id}_confusion_matrix.png",
        f"Test confusion matrix at the 0.5 cutoff ({spec.display_name})",
        alt=f"Confusion matrix of {spec.display_name} on the test split",
    )
with fig_b.container(border=True, height="stretch"):
    show_figure(
        f"clf_{spec.model_id}_roc_pr.png",
        f"Test ROC and precision-recall curves ({spec.display_name})",
        alt=f"ROC and precision-recall curves of {spec.display_name} on the test split",
    )
