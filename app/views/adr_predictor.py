"""Live ADR regression predictor page backed by registered models."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from common import (
    TABLES_DIR,
    booking_input_form,
    format_model_option,
    get_cached_model,
    load_csv_cached,
    show_figure,
)
from hotel_ml.inference import artifact_status, predict_adr
from hotel_ml.registry import get_champion, get_model, get_model_metrics, get_models

st.caption(
    "Predict nightly average daily rate (ADR) using any registered regression model "
    "and inspect its live decomposition or benchmark comparison."
)

specs = get_models("regression")
model_ids = [s.model_id for s in specs]
champ_id = get_champion("regression").model_id
spec_by_id = {s["model_id"]: s for s in artifact_status("regression")}

form_col, result_col = st.columns([1.35, 1.0], gap="medium")

with form_col:
    booking_df = booking_input_form("adr")

with result_col.container(border=True):
    st.markdown("**Model selection and rate forecast**")
    default_idx = model_ids.index(champ_id) if champ_id in model_ids else 0
    chosen_raw = st.selectbox(
        "Regression model",
        model_ids,
        index=default_idx,
        format_func=lambda mid: format_model_option(get_model("regression", mid)),
        key="adr_selected_model",
    )
    selected_id = chosen_raw if isinstance(chosen_raw, str) else champ_id
    selected_spec = get_model("regression", selected_id)
    st.caption(selected_spec.description)

    if not spec_by_id.get(selected_id, {}).get("exists", False):
        st.warning(
            f"Missing artifact for `{selected_spec.display_name}`. "
            f"Run `python run_pipeline.py --task regression --models {selected_id}` or open Artifacts and pipeline.",
            icon=":material/warning:",
        )
    else:
        model = get_cached_model("regression", selected_id)
        pred_adr = predict_adr(booking_df, model_id=selected_id, model=model)
        total_nights = int(booking_df["StaysInWeekendNights"].iloc[0]) + int(
            booking_df["StaysInWeekNights"].iloc[0]
        )
        est_stay_total = pred_adr * total_nights

        metrics = get_model_metrics("regression", selected_id)
        r2_val = metrics.get("r2")
        rmse_val = metrics.get("rmse")
        mae_val = metrics.get("mae")

        if hasattr(model, "predict_components"):
            lin_part, res_part = model.predict_components(booking_df)
            lin_val = float(lin_part[0])
            res_val = float(res_part[0])
            delta_text = f"XGB residual {res_val:+.2f} EUR"
            chart_df = pd.DataFrame(
                {
                    "component": ["Ridge base", "XGB residual", "Final ADR"],
                    "eur": [round(lin_val, 2), round(res_val, 2), round(pred_adr, 2)],
                }
            )
            chart_alt = (
                f"ADR decomposition: Ridge trend base {lin_val:.2f} EUR plus "
                f"XGBoost residual {res_val:+.2f} EUR equals {pred_adr:.2f} EUR"
            )
        else:
            delta_text = selected_spec.model_family
            splits_df = load_csv_cached(str(TABLES_DIR / "data_quality_split_diagnostics.csv"))
            test_mean, test_median = pred_adr, pred_adr
            if splits_df is not None and (splits_df["split"] == "test").any():
                row = splits_df[splits_df["split"] == "test"].iloc[0]
                test_mean = float(row["adr_mean"])
                test_median = float(row["adr_median"])
            chart_df = pd.DataFrame(
                {
                    "component": ["Predicted ADR", "2017 Test mean", "2017 Test median"],
                    "eur": [round(pred_adr, 2), round(test_mean, 2), round(test_median, 2)],
                }
            )
            chart_alt = (
                f"Predicted ADR {pred_adr:.2f} EUR compared against 2017 test mean "
                f"{test_mean:.2f} EUR and median {test_median:.2f} EUR"
            )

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
            f"{r2_val:.4f}" if r2_val is not None else "n/a",
            delta=f"RMSE €{rmse_val:.2f}" if rmse_val is not None else (f"MAE €{mae_val:.2f}" if mae_val is not None else "Chronological test"),
            delta_color="off",
            border=True,
            height="stretch",
        )

        st.echarts_chart(
            {
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "grid": {"left": "3%", "right": "5%", "top": 18, "bottom": 24, "containLabel": True},
                "dataset": {"source": chart_df},
                "xAxis": {"type": "category", "axisLabel": {"interval": 0}},
                "yAxis": {"type": "value", "name": "EUR"},
                "series": [
                    {
                        "type": "bar",
                        "name": "ADR (EUR)",
                        "encode": {"x": "component", "y": "eur"},
                    }
                ],
            },
            height=240,
            alt=chart_alt,
        )

with st.expander("Approved 18-column input preview", icon=":material/table_chart:"):
    st.dataframe(
        booking_df,
        hide_index=True,
        alt="Validated 18-column booking feature row passed into the ADR regression pipeline",
    )

fig_a, fig_b = st.columns(2)
with fig_a.container(border=True, height="stretch"):
    show_figure(
        "reg_hybrid_actual_vs_pred.png",
        "Test actual versus predicted ADR (Hybrid Ridge + XGBoost)",
        alt="Scatter plot of chronological test actual ADR versus predicted ADR tightly following the diagonal",
    )
with fig_b.container(border=True, height="stretch"):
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
