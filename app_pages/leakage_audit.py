"""Selected champion models and booking-time leakage audit page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from hotel_ml.data import APPROVED_INPUT_COLUMNS, FORBIDDEN_COLUMNS

st.caption(
    "Summary of final deployed champion models alongside the strict booking-time feature contract "
    "and excluded post-booking leakage columns."
)

CHAMPIONS = [
    {
        "task": "Regression (ADR)",
        "badge": "Deployed champion",
        "color": "green",
        "model": "Hybrid Ridge (alpha=200) + XGBoost",
        "scores": "Test R2 0.7481 | RMSE 20.90 EUR | MAE 15.30 EUR | WAPE 12.71%",
        "rationale": "Combines Ridge linear multi-year inflation trend with XGBoost residual adjustments.",
    },
    {
        "task": "Classification (IsCanceled)",
        "badge": "Deployed champion",
        "color": "green",
        "model": "XGBoost Run 2 (Balanced + Calibrated)",
        "scores": "Test ROC-AUC 0.7728 | PR-AUC 0.6941 | BalAcc 0.7005 | Lift 2.35x",
        "rationale": "Best chronological ranking and balanced recall without Year leakage; calibrated variant hits ECE 0.0310.",
    },
    {
        "task": "Clustering (Segments)",
        "badge": "Dual champions",
        "color": "blue",
        "model": "K-Means (k=6) + GMM (k=3, tied) on PCA 90%",
        "scores": "Silhouette 0.2076 / 0.2087 | 68.87 EUR ADR spread | 39.21 pp cancel spread",
        "rationale": "Separates high-risk advance groups from stable short-notice corporate bookings strictly unsupervised.",
    },
]

cols = st.columns(3)
for col, item in zip(cols, CHAMPIONS):
    with col.container(border=True, height="stretch"):
        st.badge(item["badge"], icon=":material/verified:", color=item["color"])
        st.subheader(item["task"])
        st.markdown(f"**{item['model']}**")
        st.caption(item["scores"])
        st.write(item["rationale"])

st.space("small")

with st.container(border=True):
    st.subheader("Booking-time leakage audit", icon=":material/shield:")
    st.caption(
        "Predictions rely exclusively on fields available when a booking is created; "
        "post-booking confirmation, deposit, and stay outcome columns are blocked at schema validation."
    )

    schema_df = pd.DataFrame(
        {
            "Approved booking-time inputs (18)": pd.Series(list(APPROVED_INPUT_COLUMNS), dtype="string"),
            "Excluded post-booking / leakage columns": pd.Series(list(FORBIDDEN_COLUMNS), dtype="string"),
        }
    )
    st.dataframe(
        schema_df,
        hide_index=True,
        alt="Side-by-side schema table of the 18 approved booking-time input columns and excluded post-booking leakage columns",
    )

    st.markdown(
        "**Verified integrity guards**\n"
        "- Zero chronological overlap between `final_train` (through 2016-12-29) and `test` (2017-01-01 onward).\n"
        "- Rare `Agent` frequency grouping (`min_frequency`) is fit inside each sklearn pipeline on training folds only.\n"
        "- The single extreme `ADR = 5400` training outlier is capped inside training preprocessing, leaving test evaluation untouched.\n"
        "- Sparse `Children` and `Babies` counts (`0.46%`) are collapsed into binary `HasKids` only inside unsupervised clustering distances."
    )
