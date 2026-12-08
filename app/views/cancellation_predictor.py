"""Live cancellation risk classification predictor backed by selectable registry models."""

from __future__ import annotations

import streamlit as st

from common import (
    booking_input_form,
    format_model_option,
    get_cached_model,
    render_train_missing_button,
    show_figure,
)
from hotel_ml.inference import all_artifact_status, predict_cancellation
from hotel_ml.registry import get_model_metrics, get_model_spec, load_gui_selection

st.caption(
    "Estimate booking cancellation probability using any enabled classifier and an adjustable "
    "decision threshold."
)

selection = load_gui_selection()
champ_id = selection["champions"]["classification"]
displayed_ids = selection["displayed_models"]["classification"]
spec_by_id = {s["model_id"]: s for s in all_artifact_status(task="classification")}

form_col, result_col = st.columns([1.35, 1.0], gap="medium")

with form_col:
    booking_df = booking_input_form("clf")

with result_col.container(border=True):
    st.markdown("**Scoring settings and risk forecast**")
    default_idx = displayed_ids.index(champ_id) if champ_id in displayed_ids else 0
    chosen_raw = st.selectbox(
        "Classification model",
        displayed_ids,
        index=default_idx,
        format_func=lambda mid: format_model_option(get_model_spec("classification", mid), champ_id),
        key="clf_selected_model",
    )
    selected_id = chosen_raw if isinstance(chosen_raw, str) else champ_id
    selected_spec = get_model_spec("classification", selected_id)
    st.caption(selected_spec.description)

    threshold = st.slider(
        "Decision threshold",
        min_value=0.20,
        max_value=0.80,
        value=0.50,
        step=0.01,
        key="clf_threshold",
    )

    art_info = spec_by_id.get(selected_id, {})
    if not art_info.get("exists", False):
        render_train_missing_button(
            "classification", selected_id, selected_spec.display_name, "train_clf_missing"
        )
    else:
        model = get_cached_model(selected_id, task="classification")
        res = predict_cancellation(booking_df, threshold=threshold, model_id=selected_id, model=model)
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
            alt=f"Predicted cancellation probability is {prob_pct:.1f}% ({band}), outcome classified as {res['label']}",
        )

        metrics = get_model_metrics("classification", selected_id)
        roc_val = metrics.get("roc_auc")
        pr_val = metrics.get("pr_auc")
        ece_val = metrics.get("ece_10bin")
        bal_acc = metrics.get("balanced_accuracy")

        if ece_val is not None and selected_id == "xgboost_calibrated":
            sub_delta = f"ECE {ece_val:.4f}"
        elif pr_val is not None:
            sub_delta = f"PR-AUC {pr_val:.4f}"
        elif bal_acc is not None:
            sub_delta = f"BalAcc {bal_acc:.1%}"
        else:
            sub_delta = selected_spec.model_family

        m1, m2 = st.columns(2)
        outcome_short = "Cancel" if res["prediction"] == 1 else "Not canceled"
        m1.metric(
            "Prediction",
            outcome_short,
            delta=f"Cutoff {threshold:.0%}",
            delta_color="off",
            border=True,
            height="stretch",
        )
        m2.metric(
            "Test ROC-AUC",
            f"{roc_val:.4f}" if roc_val is not None else "n/a",
            delta=sub_delta,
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
with fig_a.container(border=True, height="stretch"):
    show_figure(
        "clf_xgb_confusion_matrix.png",
        "Test confusion matrix (Balanced XGBoost)",
        alt="Confusion matrix on 13,321 chronological test bookings showing balanced recall and precision",
    )
with fig_b.container(border=True, height="stretch"):
    show_figure(
        "clf_xgb_roc_pr.png",
        "Test ROC and precision-recall curves",
        alt="ROC curve and Precision-Recall curve evaluated on 2017 chronological test bookings",
    )
