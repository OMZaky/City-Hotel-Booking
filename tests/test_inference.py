"""Tests for booking schema, saved-artifact inference, and Streamlit multipage app."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from hotel_ml.data import APPROVED_INPUT_COLUMNS
from hotel_ml.inference import (
    artifact_status,
    build_booking_row,
    predict_adr,
    predict_cancellation,
    predict_segment,
)

APP_PAGES = [
    "app_pages/overview.py",
    "app_pages/model_comparison.py",
    "app_pages/tuning_inspector.py",
    "app_pages/adr_predictor.py",
    "app_pages/cancellation_predictor.py",
    "app_pages/clustering_explorer.py",
    "app_pages/artifacts_pipeline.py",
    "app_pages/leakage_audit.py",
]


def _sample_booking():
    return build_booking_row(
        lead_time=65,
        arrival_date=dt.date(2017, 7, 15),
        stays_in_weekend_nights=2,
        stays_in_week_nights=3,
        adults=2,
        children=0,
        babies=0,
        meal="BB",
        market_segment="Online TA",
        distribution_channel="TA/TO",
        reserved_room_type="A",
        agent="9",
        customer_type="Transient",
        has_company=0,
    )


def test_build_booking_row_enforces_schema_and_scope() -> None:
    row = _sample_booking()
    assert list(row.columns) == list(APPROVED_INPUT_COLUMNS)
    assert row.loc[0, "ArrivalDateYear"] == 2017
    assert row.loc[0, "ArrivalDateMonth"] == "July"
    assert row.loc[0, "ArrivalDateDayOfMonth"] == 15

    with pytest.raises(ValueError):
        build_booking_row(
            lead_time=10,
            arrival_date="2017-07-01",
            stays_in_weekend_nights=0,
            stays_in_week_nights=0,
            adults=2,
        )


def test_saved_artifacts_predict_end_to_end() -> None:
    status = artifact_status()
    assert all(info["exists"] for info in status.values())

    row = _sample_booking()
    adr = predict_adr(row)
    assert np.isfinite(adr) and adr >= 0.0

    clf_bal = predict_cancellation(row, threshold=0.50, calibrated=False)
    clf_cal = predict_cancellation(row, threshold=0.50, calibrated=True)
    for res in (clf_bal, clf_cal):
        assert 0.0 <= res["probability"] <= 1.0
        assert res["prediction"] in (0, 1)

    km_seg = predict_segment(row, method="kmeans")
    gmm_seg = predict_segment(row, method="gmm")
    assert 0 <= km_seg["cluster_id"] < 6
    assert 0 <= gmm_seg["cluster_id"] < 3
    assert np.isclose(sum(gmm_seg["probabilities"]), 1.0, atol=1e-5)


def test_streamlit_app_renders_all_pages_without_errors() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(app_path, default_timeout=25.0).run()
    assert not at.exception

    for page_file in APP_PAGES:
        at.switch_page(page_file).run()
        assert not at.exception, f"Page '{page_file}' raised exception: {at.exception}"


def test_streamlit_predictor_and_audit_interactions() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(app_path, default_timeout=25.0).run()

    # Model comparison: all 4 segmented control views render without errors
    at.switch_page("app_pages/model_comparison.py").run()
    for view in ("Regression (ADR)", "Classification (IsCanceled)", "Clustering (Segments)", "PCA and LDA"):
        at.segmented_control(key="comparison_view").set_value(view).run()
        assert not at.exception, f"Comparison view '{view}' failed: {at.exception}"

    # ADR predictor: switching preset updates form values and renders prediction metrics
    at.switch_page("app_pages/adr_predictor.py").run()
    assert not at.exception
    at.segmented_control(key="adr_preset").set_value("3-adult group").run()
    assert not at.exception
    assert at.session_state["adr_adults"] == 3
    assert len(at.metric) == 3

    at.segmented_control(key="adr_preset").set_value("Corporate stay").run()
    assert not at.exception
    assert at.session_state["adr_has_company"] is True

    # Cancellation predictor: switching variant updates metrics without error
    at.switch_page("app_pages/cancellation_predictor.py").run()
    assert not at.exception
    at.segmented_control(key="clf_model_variant").set_value("Calibrated (spw=1.0)").run()
    assert not at.exception
    assert any("ECE 0.0310" in m.delta for m in at.metric)

    # Leakage audit: two separate schema tables with zero missing cells (18 approved, 12 excluded)
    at.switch_page("app_pages/leakage_audit.py").run()
    assert not at.exception
    assert len(at.dataframe) == 2
    assert len(at.dataframe[0].value) == 18
    assert len(at.dataframe[1].value) == 12
    assert int(at.dataframe[0].value.isna().sum().sum()) == 0
    assert int(at.dataframe[1].value.isna().sum().sum()) == 0
