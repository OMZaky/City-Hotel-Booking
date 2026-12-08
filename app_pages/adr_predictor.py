"""Live ADR regression predictor page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app_pages._common import booking_input_form, get_cached_model, show_figure
from hotel_ml.inference import artifact_status, predict_adr

st.caption(
    "Predict nightly average daily rate (ADR) using the Hybrid Ridge and XGBoost champion, "
    "separating multi-year linear pricing trends from non-linear booking effects."
)

form_col, result_col = st.columns([1.35, 1.0], gap="medium")

with form_col:
    booking_df = booking_input_form("adr")

with result_col:
    status = artifact_status()["regression"]
    if not status["exists"]:
        st.warning(
            "Missing regression artifact (`hybrid_ridge_xgb_model.joblib`). "
            "Run `python run_pipeline.py --task regression` or open Artifacts and pipeline.",
            icon=":material/warning:",
        )
    else:
        model = get_cached_model("regression")
        pred_adr = predict_adr(booking_df, model=model)
        lin_part, res_part = model.predict_components(booking_df)
        lin_val = float(lin_part[0])
        res_val = float(res_part[0])
        total_nights = int(
            booking_df.loc[0, "StaysInWeekendNights"] + booking_df.loc[0, "StaysInWeekNights"]
        )
        est_stay_total = pred_adr * total_nights

        with st.container(border=True):
            st.markdown("**Predicted rate breakdown**")
            st.metric(
                "Predicted nightly ADR",
                f"€{pred_adr:.2f}",
                delta=f"XGB residual {res_val:+.2f} EUR",
                delta_color="off",
                border=True,
            )

            m1, m2 = st.columns(2)
            m1.metric(
                "Stay total",
                f"€{est_stay_total:.2f}",
                delta=f"{total_nights} nights",
                delta_color="off",
                border=True,
                height="stretch",
            )
            m2.metric(
                "Champion test R2",
                "0.7481",
                delta="RMSE €20.90",
                delta_color="off",
                border=True,
                height="stretch",
            )

            decomp_df = pd.DataFrame(
                {
                    "component": ["Ridge base", "XGB residual", "Final ADR"],
                    "eur": [round(lin_val, 2), round(res_val, 2), round(pred_adr, 2)],
                }
            )
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": "3%", "right": "5%", "top": 18, "bottom": 26, "containLabel": True},
                    "dataset": {"source": decomp_df},
                    "xAxis": {"type": "category", "axisLabel": {"interval": 0}},
                    "yAxis": {"type": "value", "name": "EUR"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "ADR component (EUR)",
                            "encode": {"x": "component", "y": "eur"},
                        }
                    ],
                },
                height=240,
                alt=f"ADR decomposition: Ridge trend base {lin_val:.2f} EUR plus XGBoost residual {res_val:+.2f} EUR equals {pred_adr:.2f} EUR",
            )

with st.expander("Approved 18-column input preview", icon=":material/table_chart:"):
    st.dataframe(
        booking_df,
        hide_index=True,
        alt="Validated 18-column booking feature row passed into the ADR regression pipeline",
    )

fig_a, fig_b = st.columns(2)
with fig_a:
    with st.container(border=True, height="stretch"):
        show_figure(
            "reg_hybrid_actual_vs_pred.png",
            "Test actual versus predicted ADR (Hybrid Ridge + XGBoost)",
            alt="Scatter plot of chronological test actual ADR versus predicted ADR tightly following the diagonal",
        )
with fig_b:
    with st.container(border=True, height="stretch"):
        show_figure(
            "reg_hybrid_residuals.png",
            "Chronological test residual distribution",
            alt="Residual plot showing near-zero centered prediction errors across predicted ADR ranges",
        )

with st.container(border=True):
    show_figure(
        "reg_winner_monthly_drift.png",
        "Monthly ADR drift tracking on 2017 chronological test arrivals",
        alt="Monthly actual versus Hybrid Ridge plus XGBoost predicted ADR trajectory across 2017 arrival months",
    )
