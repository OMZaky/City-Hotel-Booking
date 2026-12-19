"""Tests for model registry, inference, and simplified multipage Streamlit app."""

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
from hotel_ml.registry import get_champion, get_model_metrics, get_models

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


def test_registry_and_metrics_lookup() -> None:
    assert get_champion("regression").model_id == "xgboost"
    assert get_champion("classification").model_id == "linear_svm"
    assert get_champion("clustering").model_id == "kmeans"
    assert len(get_models("regression")) == 5
    assert len(get_models("classification")) == 6
    assert len(get_models("clustering")) == 2

    reg_metrics = get_model_metrics("regression", "linear")
    assert "r2" in reg_metrics and reg_metrics["r2"] > 0.65


def test_saved_artifacts_predict_across_champions_and_alternatives() -> None:
    rows = artifact_status()
    assert len(rows) == 13
    assert all(r["exists"] for r in rows)

    booking = _sample_booking()
    for mid in ("xgboost", "hybrid_ridge_xgb", "random_forest", "mlp", "linear"):
        adr = predict_adr(booking, model_id=mid)
        assert np.isfinite(adr) and adr >= 0.0

    for cid in ("linear_svm", "xgboost_balanced", "random_forest", "logreg", "mlp", "knn"):
        clf_res = predict_cancellation(booking, threshold=0.50, model_id=cid)
        assert 0.0 <= clf_res["probability"] <= 1.0
        assert clf_res["prediction"] in (0, 1)

    km_seg = predict_segment(booking, model_id="kmeans")
    gmm_seg = predict_segment(booking, model_id="gmm")
    assert 0 <= km_seg["cluster_id"] < 4
    assert 0 <= gmm_seg["cluster_id"] < 6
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

    # Tuning inspector: all 3 task tabs render cleanly
    at.switch_page("views/tuning_inspector.py").run()
    for task in ("Regression (ADR)", "Classification (IsCanceled)", "Clustering (Segments)"):
        at.segmented_control(key="tuning_task_choice").set_value(task).run()
        assert not at.exception, f"Tuning inspector tab '{task}' failed: {at.exception}"

    # ADR predictor: switching presets and switching to Hybrid / Linear works
    at.switch_page("views/adr_predictor.py").run()
    assert not at.exception
    at.segmented_control(key="adr_preset").set_value("3-adult group").run()
    assert at.session_state["adr_adults"] == 3
    at.selectbox(key="adr_selected_model").select("hybrid_ridge_xgb").run()
    assert not at.exception
    assert len(at.metric) == 3
    at.selectbox(key="adr_selected_model").select("linear").run()
    assert not at.exception
    assert len(at.metric) == 3

    # Cancellation predictor: switching to Linear SVM works
    at.switch_page("views/cancellation_predictor.py").run()
    assert not at.exception
    at.selectbox(key="clf_selected_model").select("linear_svm").run()
    assert not at.exception
    assert len(at.metric) == 2

    # Clustering explorer: switching to gmm works
    at.switch_page("views/clustering_explorer.py").run()
    assert not at.exception
    at.selectbox(key="clust_selected_model").select("gmm").run()
    assert not at.exception

    # Leakage audit: two separate schema tables with zero missing cells
    at.switch_page("views/leakage_audit.py").run()
    assert not at.exception
    assert len(at.dataframe) == 2
    assert len(at.dataframe[0].value) == 18
    assert len(at.dataframe[1].value) == 12
    assert int(at.dataframe[0].value.isna().sum().sum()) == 0
    assert int(at.dataframe[1].value.isna().sum().sum()) == 0


def test_app_figures_and_tables_exist() -> None:
    root = Path(__file__).resolve().parents[1]
    fig_dir = root / "reports" / "figures"
    tables_dir = root / "reports" / "tables"

    assert (tables_dir / "app_split_summary.json").exists()
    assert (tables_dir / "dr_comparison.csv").exists()
    assert (tables_dir / "baseline_vs_tuned.csv").exists()

    import pandas as pd

    bvt = pd.read_csv(tables_dir / "baseline_vs_tuned.csv")
    assert len(bvt[bvt["task"] == "regression"]) == 5
    assert len(bvt[bvt["task"] == "classification"]) == 6
    assert len(bvt[bvt["task"] == "clustering"]) == 3

    expected_figs = [
        "eda_adr_cancel_overview.png",
        "eda_feature_correlations.png",
        "dr_pca_variance.png",
        "dr_lda_separation.png",
        "clust_kmeans_pca2d.png",
        "clust_gmm_pca2d.png",
        "clust_agg_dendrogram.png",
    ]
    for spec in get_models("regression"):
        expected_figs.append(f"reg_{spec.model_id}_actual_vs_pred.png")
        expected_figs.append(f"reg_{spec.model_id}_residuals.png")
    for spec in get_models("classification"):
        expected_figs.append(f"clf_{spec.model_id}_confusion_matrix.png")
        expected_figs.append(f"clf_{spec.model_id}_roc_pr.png")

    for name in expected_figs:
        assert (fig_dir / name).exists(), f"Missing app figure: {name}"
