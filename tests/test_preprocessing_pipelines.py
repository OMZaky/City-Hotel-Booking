"""Preprocessing, feature engineering, clustering builder, and serialization smoke tests."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline

from hotel_ml.config import load_task_config
from hotel_ml.data import load_cleaned_h2, load_task_datasets, run_data_diagnostics
from hotel_ml.evaluation import (
    evaluate_classification,
    evaluate_clustering,
    evaluate_regression,
)
from hotel_ml.inference import build_booking_row
from hotel_ml.preprocessing import (
    apply_training_target_cap,
    build_clustering_preprocessor,
    build_supervised_preprocessor,
)


def test_supervised_pipeline_fit_transform_unseen_agent_and_joblib_roundtrip(tmp_path: Path) -> None:
    ds = load_task_datasets("classification")
    X_tr = ds.X_train.iloc[:2000]
    y_tr = ds.y_train.iloc[:2000]
    X_va = ds.X_val.iloc[:500]
    y_va = ds.y_val.iloc[:500]

    pipe = Pipeline(
        steps=[
            (
                "prep",
                build_supervised_preprocessor(
                    include_arrival_year=False,
                    scale_numeric=True,
                    sparse_output=False,
                    min_agent_frequency=20,
                ),
            ),
            ("clf", LogisticRegression(max_iter=500, random_state=42)),
        ]
    )
    pipe.fit(X_tr, y_tr)

    preds = pipe.predict(X_va)
    probs = pipe.predict_proba(X_va)[:, 1]
    metrics = evaluate_classification(y_va.to_numpy(), preds, probs)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["pr_auc"] <= 1.0

    # Serialize via joblib and verify single-row inference with unseen Agent + missing Children
    artifact = tmp_path / "clf_smoke.joblib"
    joblib.dump(pipe, artifact)
    loaded = joblib.load(artifact)

    sample = build_booking_row(
        lead_time=45,
        arrival_date="2017-03-15",
        stays_in_weekend_nights=1,
        stays_in_week_nights=2,
        adults=2,
        children=float("nan"),
        babies=0,
        agent="UNSEEN_AGENT_99999",
    )
    prob = float(loaded.predict_proba(sample)[0, 1])
    assert np.isfinite(prob) and 0.0 <= prob <= 1.0


def test_regression_pipeline_smoke() -> None:
    ds = load_task_datasets("regression")
    X_tr = ds.X_train.iloc[:2000]
    y_tr = ds.y_train.iloc[:2000]
    X_va = ds.X_val.iloc[:500]
    y_va = ds.y_val.iloc[:500]

    pipe = Pipeline(
        steps=[
            ("prep", build_supervised_preprocessor(include_arrival_year=True, scale_numeric=True)),
            ("reg", Ridge(alpha=1.0)),
        ]
    )
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_va)
    assert np.all(np.isfinite(preds))
    m = evaluate_regression(y_va.to_numpy(), preds)
    assert m["rmse"] > 0 and m["mae"] > 0


def test_clustering_preprocessor_excludes_targets_and_produces_finite_matrix() -> None:
    cfg = load_task_config("clustering")
    df = load_cleaned_h2().iloc[:1000]

    feat_cols = (
        cfg["features"]["numerical"]
        + cfg["features"]["binary"]
        + cfg["features"]["categorical"]
    )
    assert "ADR" not in feat_cols and "IsCanceled" not in feat_cols

    prep = build_clustering_preprocessor(
        numerical_cols=cfg["features"]["numerical"],
        categorical_cols=cfg["features"]["categorical"],
        binary_cols=cfg["features"]["binary"],
        log1p_cols=cfg["features"]["log1p_numerical"],
        use_log1p=True,
    )
    X_mat = prep.fit_transform(df[feat_cols])
    assert X_mat.shape[0] == 1000
    assert np.all(np.isfinite(X_mat))

    # Synthetic 2-cluster check on evaluation helper
    fake_labels = np.array([0] * 500 + [1] * 500)
    cm = evaluate_clustering(X_mat, fake_labels, silhouette_sample_size=500)
    assert cm["n_clusters"] == 2
    assert np.isfinite(cm["silhouette"]) and np.isfinite(cm["davies_bouldin"])


def test_training_only_target_cap_and_rare_undefined_grouping() -> None:
    ds = load_task_datasets("regression")
    X_cap, y_cap, n_dropped = apply_training_target_cap(ds.X_train, ds.y_train, upper_cap=1000.0, mode="drop")
    assert n_dropped == 1
    assert len(X_cap) == len(ds.X_train) - 1 == 31_006
    assert y_cap.max() <= 1000.0
    # Validation and test targets are never touched
    assert len(ds.y_val) == 9_272
    assert len(ds.y_test) == 13_321

    prep = build_supervised_preprocessor(min_low_card_frequency=5, min_agent_frequency=50)
    prep.fit(ds.X_train)
    feat_names = list(prep.named_steps["transform"].get_feature_names_out())
    assert not any("MarketSegment_Undefined" in f for f in feat_names)
    assert not any("DistributionChannel_Undefined" in f for f in feat_names)
    assert any("ReservedRoomType_C" in f for f in feat_names)


def test_data_diagnostics_and_seaborn_eda_figures() -> None:
    diag = run_data_diagnostics(save_figures=True)
    assert diag["cleaning_audit"]["cleaned_rows"] == 78_676
    assert diag["train_anomalies"]["train_adr_over_500_count"] == 1
    assert diag["train_anomalies"]["train_babies_over_2_count"] == 2
    for fig_name in ("eda_train_overview", "eda_train_correlations", "split_censoring_and_drift"):
        assert Path(diag["figures"][fig_name]).exists()

