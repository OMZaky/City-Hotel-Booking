"""Live cancellation risk classification predictor page."""

from __future__ import annotations

import streamlit as st

from app_pages._common import booking_input_form, get_cached_model, show_figure
from hotel_ml.inference import artifact_status, predict_cancellation

st.caption(
    "Estimate booking cancellation probability with XGBoost Run 2, switching between "
    "balanced ranking (scale_pos_weight=1.41) and well-calibrated probabilities (ECE 0.0310)."
)

form_col, result_col = st.columns([1.35, 1.0], gap="medium")

with form_col:
    booking_df = booking_input_form("clf")

with result_col:
    with st.container(border=True):
        st.markdown("**Scoring settings and risk forecast**")
        mode = st.segmented_control(
            "Model variant",
            ["Balanced (spw=1.41)", "Calibrated (spw=1.0)"],
            default="Balanced (spw=1.41)",
            required=True,
            key="clf_model_variant",
        )
        threshold = st.slider(
            "Decision threshold",
            min_value=0.20,
            max_value=0.80,
            value=0.50,
            step=0.01,
            key="clf_threshold",
        )

        calibrated = mode.startswith("Calibrated")
        art_key = "classification_calibrated" if calibrated else "classification_balanced"
        if not artifact_status()[art_key]["exists"]:
            st.warning(
                f"Missing `{art_key}` artifact. Run `python run_pipeline.py --task classification` "
                "or open Artifacts and pipeline.",
                icon=":material/warning:",
            )
        else:
            model = get_cached_model(art_key)
            res = predict_cancellation(booking_df, threshold=threshold, calibrated=calibrated, model=model)
            prob_pct = round(res["probability"] * 100.0, 1)

            band = res["risk_band"]
            if band == "High Risk":
                st.badge("High cancellation risk", icon=":material/warning:", color="red")
            elif band == "Medium Risk":
                st.badge("Medium cancellation risk", icon=":material/schedule:", color="orange")
            else:
                st.badge("Low cancellation risk", icon=":material/check_circle:", color="green")

            st.echarts_chart(
                {
                    "series": [
                        {
                            "type": "gauge",
                            "startAngle": 200,
                            "endAngle": -20,
                            "min": 0,
                            "max": 100,
                            "progress": {"show": True, "width": 14},
                            "axisLine": {"lineStyle": {"width": 14}},
                            "pointer": {"show": True, "length": "58%"},
                            "axisTick": {"show": False},
                            "splitLine": {"length": 8},
                            "detail": {
                                "valueAnimation": True,
                                "formatter": "{value}%",
                                "fontSize": 22,
                                "offsetCenter": [0, "55%"],
                            },
                            "data": [{"value": prob_pct, "name": "Cancel probability"}],
                        }
                    ]
                },
                height=240,
                alt=f"Predicted cancellation probability is {prob_pct:.1f}% ({band}), outcome classified as {res['label']}",
            )

            m1, m2 = st.columns(2)
            m1.metric(
                "Predicted outcome",
                res["label"],
                delta=f"Cutoff {threshold:.0%}",
                delta_color="off",
                border=True,
                height="stretch",
            )
            m2.metric(
                "Test ranking",
                "ROC-AUC 0.7728" if not calibrated else "ROC-AUC 0.7715",
                delta="PR-AUC 0.6941" if not calibrated else "PR-AUC 0.6927 | ECE 0.0310",
                delta_color="off",
                border=True,
                height="stretch",
            )

with st.expander("Approved 18-column input preview", icon=":material/table_chart:"):
    st.dataframe(
        booking_df,
        hide_index=True,
        alt="Validated 18-column booking feature row passed into the cancellation classifier",
    )

fig_a, fig_b = st.columns(2)
with fig_a:
    with st.container(border=True, height="stretch"):
        show_figure(
            "clf_xgb_confusion_matrix.png",
            "Test confusion matrix (Balanced XGBoost)",
            alt="Confusion matrix on 13,321 chronological test bookings showing balanced recall and precision",
        )
with fig_b:
    with st.container(border=True, height="stretch"):
        show_figure(
            "clf_xgb_roc_pr.png",
            "Test ROC and precision-recall curves",
            alt="ROC curve (AUC 0.7728) and Precision-Recall curve (AUC 0.6941) evaluated on 2017 test bookings",
        )
