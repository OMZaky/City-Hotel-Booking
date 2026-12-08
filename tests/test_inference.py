"""Tests for model registry, GUI selection config, inference, and multipage Streamlit UI."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from hotel_ml.data import APPROVED_INPUT_COLUMNS
from hotel_ml.inference import (
    all_artifact_status,
    artifact_status,
    build_booking_row,
    predict_adr,
    predict_cancellation,
    predict_segment,
)
from hotel_ml.registry import (
    get_model_metrics,
    load_gui_selection,
    save_gui_selection,
)

APP_PAGES = [
    "views/overview.py",
    "views/model_comparison.py",
    "views/tuning_inspector.py",
    "views/adr_predictor.py",
    "views/cancellation_predictor.py",
    "views/clustering_explorer.py",
    "views/artifacts_pipeline.py",
    "views/leakage_audit.py",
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


def test_registry_selection_roundtrip_and_metrics(tmp_path: Path) -> None:
    cfg_path = tmp_path / "gui_models.yaml"
    custom = {
        "champions": {
            "regression": "ridge",
            "classification": "random_forest",
            "clustering": "gmm",
        },
        "displayed_models": {
            "regression": ["ridge", "hybrid_ridge_xgb"],
            "classification": ["random_forest", "xgboost_balanced"],
            "clustering": ["gmm", "kmeans"],
        },
    }
    saved = save_gui_selection(custom, config_path=cfg_path)
    reloaded = load_gui_selection(config_path=cfg_path)
    assert reloaded == saved
    assert reloaded["champions"]["regression"] == "ridge"

    reg_metrics = get_model_metrics("regression", "ridge")
    assert "r2" in reg_metrics and reg_metrics["r2"] > 0.65


def test_saved_artifacts_predict_across_champions_and_alternatives() -> None:
    status = artifact_status()
    assert all(info["exists"] for info in status.values())
    all_rows = all_artifact_status()
    assert len(all_rows) == 15
    assert all(row["exists"] for row in all_rows)

    row = _sample_booking()
    for mid in ("hybrid_ridge_xgb", "ridge", "xgboost"):
        adr = predict_adr(row, model_id=mid)
        assert np.isfinite(adr) and adr >= 0.0

    for cid in ("xgboost_balanced", "xgboost_calibrated", "logreg", "random_forest"):
        clf_res = predict_cancellation(row, threshold=0.50, model_id=cid)
        assert 0.0 <= clf_res["probability"] <= 1.0
        assert clf_res["prediction"] in (0, 1)

    km_seg = predict_segment(row, model_id="kmeans")
    gmm_seg = predict_segment(row, model_id="gmm")
    em_seg = predict_segment(row, model_id="emeans")
    assert 0 <= km_seg["cluster_id"] < 6
    assert 0 <= gmm_seg["cluster_id"] < 3
    assert 0 <= em_seg["cluster_id"] < 2
    assert np.isclose(sum(gmm_seg["probabilities"]), 1.0, atol=1e-5)


def test_streamlit_app_renders_all_pages_without_errors() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app" / "main.py"
    at = AppTest.from_file(app_path, default_timeout=25.0).run()
    assert not at.exception

    for page_file in APP_PAGES:
        at.switch_page(page_file).run()
        assert not at.exception, f"Page '{page_file}' raised exception: {at.exception}"


def test_streamlit_dynamic_model_selection_and_audit() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app" / "main.py"
    at = AppTest.from_file(app_path, default_timeout=25.0).run()

    # Model comparison: all 4 segmented control views render cleanly
    at.switch_page("views/model_comparison.py").run()
    for view in ("Regression (ADR)", "Classification (IsCanceled)", "Clustering (Segments)", "PCA and LDA"):
        at.segmented_control(key="comparison_view").set_value(view).run()
        assert not at.exception, f"Comparison view '{view}' failed: {at.exception}"

    # ADR predictor: switching presets and switching to Ridge dynamically works
    at.switch_page("views/adr_predictor.py").run()
    assert not at.exception
    at.segmented_control(key="adr_preset").set_value("3-adult group").run()
    assert at.session_state["adr_adults"] == 3
    at.selectbox(key="adr_selected_model").select("ridge").run()
    assert not at.exception
    assert len(at.metric) == 3

    # Cancellation predictor: switching dynamically to another registered classifier works
    at.switch_page("views/cancellation_predictor.py").run()
    assert not at.exception
    at.selectbox(key="clf_selected_model").select("random_forest").run()
    assert not at.exception
    assert len(at.metric) == 2

    # Clustering explorer: switching primary model dynamically to emeans works
    at.switch_page("views/clustering_explorer.py").run()
    assert not at.exception
    at.selectbox(key="clust_primary_model").select("emeans").run()
    assert not at.exception

    # Leakage audit: two separate schema tables with zero missing cells
    at.switch_page("views/leakage_audit.py").run()
    assert not at.exception
    assert len(at.dataframe) == 2
    assert len(at.dataframe[0].value) == 18
    assert len(at.dataframe[1].value) == 12
    assert int(at.dataframe[0].value.isna().sum().sum()) == 0
    assert int(at.dataframe[1].value.isna().sum().sum()) == 0
