import json

import joblib
import streamlit as st

from common import booking_input_form
from hotel_ml.adr_v2 import ARTIFACTS_DIR, MODELS, OUTPUTS_DIR

DEPOSIT_OPTIONS = ["No Deposit", "Non Refund", "Refundable"]


@st.cache_resource
def _load_model(model_id):
    return joblib.load(ARTIFACTS_DIR / f"{model_id}.joblib")


def _load_metrics():
    path = OUTPUTS_DIR / "model_metrics.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


st.caption(
    "Linear, Random Forest and XGBoost from notebooks/regression, kept exactly as in the notebooks: "
    "trained on H2.csv with their own random 85/15 split, and they also use Deposit type. "
    "Their scores are not comparable with the ADR predictor page, which uses the team's time split."
)

form_col, result_col = st.columns([1.35, 1.0], gap="medium")

with form_col:
    booking_df = booking_input_form("adr2")
    deposit = st.selectbox("Deposit type", DEPOSIT_OPTIONS, key="adr2_deposit_type")

booking = booking_df.copy()
booking["DepositType"] = deposit

with result_col.container(border=True):
    st.markdown("**ADR model**")
    model_ids = list(MODELS)
    model_id = st.selectbox(
        "Model",
        model_ids,
        index=model_ids.index("xgboost"),   # best CV R2 in the notebooks
        format_func=MODELS.get,
        key="adr2_selected_model",
    )

    path = ARTIFACTS_DIR / f"{model_id}.joblib"
    if not path.exists():
        st.warning(
            f"Missing `{path.name}`. Run `python -m hotel_ml.adr_v2` to train the 3 models.",
            icon=":material/warning:",
        )
    else:
        model = _load_model(model_id)
        st.caption("Features: " + ", ".join(model.groups))

        adr = max(0.0, float(model.predict(booking)[0]))
        metrics = _load_metrics().get(model_id, {})

        c1, c2, c3 = st.columns(3)
        c1.metric("Predicted ADR", f"€{adr:.2f}")
        if metrics:
            c2.metric("Test R²", f"{metrics['test_r2']:.3f}")
            c3.metric("Test MAE", f"€{metrics['test_mae']:.2f}")
