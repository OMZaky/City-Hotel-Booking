import pandas as pd
import streamlit as st

from common import (
    TABLES_DIR,
    bar_chart,
    booking_input_form,
    load_json_cached,
    select_model,
    show_figure,
)
from hotel_ml.inference import predict_adr
from hotel_ml.registry import get_model_metrics

st.caption("Predict nightly ADR using any of the 5 unified regression models (85/15 GroupShuffleSplit).")

DEPOSIT_OPTIONS = ["No Deposit", "Non Refund", "Refundable"]

form_col, result_col = st.columns([1.35, 1.0], gap="medium")

with form_col:
    booking_df = booking_input_form("adr")
    deposit = st.selectbox("Deposit type (used only by Linear Regression)", DEPOSIT_OPTIONS, key="adr_deposit_type")

with result_col.container(border=True):
    st.markdown("**Model selection and rate forecast**")
    spec, model = select_model("regression", "Regression model", key="adr_selected_model")

    if model is not None:
        if spec.model_id == "linear":
            model_input_df = booking_df.copy()
            model_input_df["DepositType"] = deposit
        else:
            model_input_df = booking_df
        pred_adr = predict_adr(model_input_df, model_id=spec.model_id, model=model)
        total_nights = int(booking_df["StaysInWeekendNights"].iloc[0]) + int(
            booking_df["StaysInWeekNights"].iloc[0]
        )
        est_stay_total = pred_adr * total_nights

        metrics = get_model_metrics("regression", spec.model_id)
        r2_val = metrics.get("r2")
        rmse_val = metrics.get("rmse")
        mae_val = metrics.get("mae")

        if hasattr(model, "linear_estimator_") and hasattr(model, "residual_estimator_"):
            lin_val = float(model.linear_estimator_.predict(booking_df)[0])
            res_val = float(model.residual_estimator_.predict(booking_df)[0])
            delta_text = f"XGB residual {res_val:+.2f} EUR"
            chart_df = pd.DataFrame(
                {
                    "component": ["Ridge base", "XGB residual", "Final ADR"],
                    "eur": [round(lin_val, 2), round(res_val, 2), round(pred_adr, 2)],
                }
            )
            chart_alt = f"ADR decomposition: Ridge base {lin_val:.2f} EUR plus XGB residual {res_val:+.2f} EUR"
        else:
            delta_text = spec.model_family
            summary = load_json_cached(str(TABLES_DIR / "app_split_summary.json")) or {}
            ref = summary.get("regression_test_ref", {})
            ref_mean = float(ref.get("adr_mean", pred_adr))
            ref_median = float(ref.get("adr_median", pred_adr))
            chart_df = pd.DataFrame(
                {
                    "component": ["Predicted ADR", "Reference mean", "Reference median"],
                    "eur": [round(pred_adr, 2), round(ref_mean, 2), round(ref_median, 2)],
                }
            )
            chart_alt = f"Predicted ADR {pred_adr:.2f} EUR vs reference mean {ref_mean:.2f} EUR"

        if r2_val is not None:
            r2_text = f"{r2_val:.4f}"
        else:
            r2_text = "n/a"

        if rmse_val is not None:
            r2_delta = f"RMSE €{rmse_val:.2f}"
        elif mae_val is not None:
            r2_delta = f"MAE €{mae_val:.2f}"
        else:
            r2_delta = "85/15 GroupShuffleSplit"

        st.metric(
            "Predicted nightly ADR",
            f"€{pred_adr:.2f}",
            delta=delta_text,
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
            "Model test R2",
            r2_text,
            delta=r2_delta,
            delta_color="off",
            border=True,
            height="stretch",
        )

        bar_chart(chart_df, x="component", y="eur", y_name="EUR", height=240, alt=chart_alt)

with st.expander("Approved 18-column input preview", icon=":material/table_chart:"):
    st.dataframe(booking_df, hide_index=True, alt="Validated 18-column booking feature row")

st.markdown(f"**How {spec.display_name} did on the 85/15 GroupShuffleSplit test set**")
fig_a, fig_b = st.columns([1, 1.35])
with fig_a.container(border=True, height="stretch"):
    show_figure(
        f"reg_{spec.model_id}_actual_vs_pred.png",
        f"Actual versus predicted ADR on the test set ({spec.display_name})",
        alt=f"Scatter plot of actual vs predicted ADR for {spec.display_name}",
    )
with fig_b.container(border=True, height="stretch"):
    show_figure(
        f"reg_{spec.model_id}_residuals.png",
        f"Test residual distribution and error spread ({spec.display_name})",
        alt=f"Residual distribution and residuals vs predicted ADR for {spec.display_name}",
    )
