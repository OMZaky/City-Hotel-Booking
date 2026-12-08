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
    NonNegativeRegressor,
    ResidualHybridRegressor,
    apply_training_target_cap,
    build_clustering_preprocessor,
    build_supervised_preprocessor,
    compute_recency_weights,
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


def test_drop_arrival_month_and_recency_weights_with_randomized_search() -> None:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV

    ds = load_task_datasets("regression")
    X_tr = ds.X_train.iloc[:400].reset_index(drop=True)
    y_tr = ds.y_train.iloc[:400].reset_index(drop=True)
    X_va = ds.X_val.iloc[:150].reset_index(drop=True)
    y_va = ds.y_val.iloc[:150].reset_index(drop=True)

    prep = build_supervised_preprocessor(
        include_arrival_year=True,
        include_arrival_month=False,
        add_cyclical_calendar=True,
        scale_numeric=False,
        min_agent_frequency=20,
    )
    prep.fit(X_tr)
    feat_names = list(prep.named_steps["transform"].get_feature_names_out())
    assert not any("ArrivalDateMonth" in f for f in feat_names)
    assert any("ArrivalDateWeekNumber" in f for f in feat_names)
    assert any("MonthSin" in f for f in feat_names)

    w_tr = compute_recency_weights(X_tr, half_life_days=90.0)
    assert w_tr is not None and w_tr.shape == (len(X_tr),)
    assert np.all((w_tr > 0.0) & (w_tr <= 1.0))
    assert np.isclose(w_tr.max(), 1.0)
    assert compute_recency_weights(X_tr, half_life_days=None) is None

    import pandas as pd

    X_dev = pd.concat([X_tr, X_va], axis=0, ignore_index=True)
    y_dev = pd.concat([y_tr, y_va], axis=0, ignore_index=True)
    cv = PredefinedSplit(test_fold=np.concatenate([np.full(len(X_tr), -1), np.zeros(len(X_va))]))
    w_dev = np.concatenate([w_tr, np.ones(len(X_va), dtype=float)])

    pipe = Pipeline([
        ("prep", prep),
        ("model", NonNegativeRegressor(RandomForestRegressor(n_estimators=5, random_state=42), min_value=0.0)),
    ])
    search = RandomizedSearchCV(
        pipe,
        {"model__estimator__max_depth": [4, 6]},
        n_iter=2,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=1,
        refit=False,
        random_state=42,
        error_score="raise",
    )
    search.fit(X_dev, y_dev, model__sample_weight=w_dev)
    assert np.isfinite(search.best_score_)


def test_xgboost_pipeline_with_recency_weights_and_randomized_search() -> None:
    import pandas as pd
    from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV
    from xgboost import XGBRegressor

    ds = load_task_datasets("regression")
    X_tr = ds.X_train.iloc[:300].reset_index(drop=True)
    y_tr = ds.y_train.iloc[:300].reset_index(drop=True)
    X_va = ds.X_val.iloc[:100].reset_index(drop=True)

    prep = build_supervised_preprocessor(
        include_arrival_year=True,
        include_arrival_month=False,
        add_cyclical_calendar=True,
        scale_numeric=False,
        min_agent_frequency=20,
    )
    w_tr = compute_recency_weights(X_tr, half_life_days=90.0)
    assert w_tr is not None

    X_dev = pd.concat([X_tr, X_va], axis=0, ignore_index=True)
    y_dev = pd.concat([y_tr, ds.y_val.iloc[:100].reset_index(drop=True)], axis=0, ignore_index=True)
    cv = PredefinedSplit(test_fold=np.concatenate([np.full(len(X_tr), -1), np.zeros(len(X_va))]))
    w_dev = np.concatenate([w_tr, np.ones(len(X_va), dtype=float)])

    pipe = Pipeline([
        ("prep", prep),
        (
            "model",
            NonNegativeRegressor(
                XGBRegressor(n_estimators=5, tree_method="hist", device="cpu", random_state=42),
                min_value=0.0,
            ),
        ),
    ])
    search = RandomizedSearchCV(
        pipe,
        {"model__estimator__max_depth": [3, 5]},
        n_iter=2,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=1,
        refit=False,
        random_state=42,
        error_score="raise",
    )
    search.fit(X_dev, y_dev, model__sample_weight=w_dev)
    assert np.isfinite(search.best_score_)


def test_mlp_pipeline_smoke() -> None:
    from sklearn.neural_network import MLPRegressor

    ds = load_task_datasets("regression")
    X_tr = ds.X_train.iloc[:300].reset_index(drop=True)
    y_tr = ds.y_train.iloc[:300].reset_index(drop=True)
    X_va = ds.X_val.iloc[:100].reset_index(drop=True)

    prep = build_supervised_preprocessor(
        include_arrival_year=True,
        include_arrival_month=False,
        add_cyclical_calendar=False,
        add_stay_guest_ratios=False,
        scale_numeric=True,
        sparse_output=False,
        min_agent_frequency=20,
    )
    pipe = Pipeline([
        ("prep", prep),
        (
            "model",
            NonNegativeRegressor(
                MLPRegressor(hidden_layer_sizes=(16,), alpha=10.0, max_iter=5, random_state=42),
                min_value=0.0,
            ),
        ),
    ])
    pipe.fit(X_tr, y_tr)
    preds = pipe.predict(X_va)
    assert preds.shape == (len(X_va),)
    assert np.all(np.isfinite(preds)) and np.all(preds >= 0.0)


def test_residual_hybrid_regressor_search_and_joblib_roundtrip(tmp_path: Path) -> None:
    import pandas as pd
    from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV
    from xgboost import XGBRegressor

    ds = load_task_datasets("regression")
    X_tr = ds.X_train.iloc[:300].reset_index(drop=True)
    y_tr = ds.y_train.iloc[:300].reset_index(drop=True)
    X_va = ds.X_val.iloc[:100].reset_index(drop=True)
    y_va = ds.y_val.iloc[:100].reset_index(drop=True)

    lin_stage = Pipeline([
        (
            "prep",
            build_supervised_preprocessor(
                include_arrival_year=True,
                include_arrival_month=True,
                add_cyclical_calendar=True,
                add_stay_guest_ratios=True,
                scale_numeric=True,
                sparse_output=False,
                min_agent_frequency=20,
            ),
        ),
        ("model", Ridge(alpha=50.0)),
    ])
    res_stage = Pipeline([
        (
            "prep",
            build_supervised_preprocessor(
                include_arrival_year=False,
                include_arrival_month=False,
                add_cyclical_calendar=False,
                add_stay_guest_ratios=False,
                scale_numeric=False,
                sparse_output=False,
                min_agent_frequency=20,
            ),
        ),
        ("model", XGBRegressor(n_estimators=5, tree_method="hist", device="cpu", random_state=42)),
    ])
    hybrid = ResidualHybridRegressor(
        linear_estimator=lin_stage,
        residual_estimator=res_stage,
        min_value=0.0,
    )

    X_dev = pd.concat([X_tr, X_va], axis=0, ignore_index=True)
    y_dev = pd.concat([y_tr, y_va], axis=0, ignore_index=True)
    cv = PredefinedSplit(test_fold=np.concatenate([np.full(len(X_tr), -1), np.zeros(len(X_va))]))

    search = RandomizedSearchCV(
        hybrid,
        {
            "linear_estimator__model__alpha": [50.0, 100.0],
            "residual_estimator__model__max_depth": [3, 5],
        },
        n_iter=2,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=1,
        refit=False,
        random_state=42,
        error_score="raise",
    )
    search.fit(X_dev, y_dev)
    assert np.isfinite(search.best_score_)

    hybrid.set_params(**search.best_params_)
    hybrid.fit(X_tr, y_tr)
    lin_p, res_p = hybrid.predict_components(X_va)
    preds = hybrid.predict(X_va)
    assert lin_p.shape == res_p.shape == preds.shape == (len(X_va),)
    assert np.all(np.isfinite(preds)) and np.all(preds >= 0.0)

    artifact = tmp_path / "hybrid_smoke.joblib"
    joblib.dump(hybrid, artifact)
    loaded = joblib.load(artifact)
    np.testing.assert_allclose(loaded.predict(X_va), preds, rtol=1e-6, atol=1e-6)


def test_emeans_clustering_fit_predict_and_joblib_roundtrip(tmp_path: Path) -> None:
    from hotel_ml.tasks.clustering import EMeansClustering

    rng = np.random.default_rng(42)
    X_syn = np.vstack([
        rng.normal(0.0, 0.3, size=(100, 4)),
        rng.normal(3.0, 0.3, size=(100, 4)),
        rng.normal(-3.0, 0.3, size=(100, 4)),
    ])
    est = EMeansClustering(
        n_clusters=3,
        batch_size=64,
        n_epochs=15,
        lr_max=0.3,
        lr_min=0.02,
        n_init=2,
        random_state=42,
    )
    labels = est.fit_predict(X_syn)
    assert labels.shape == (300,)
    assert len(np.unique(labels)) == 3
    assert len(est.inertia_history_) == 15
    assert np.isfinite(est.inertia_)

    artifact = tmp_path / "emeans_smoke.joblib"
    joblib.dump(est, artifact)
    loaded = joblib.load(artifact)
    np.testing.assert_array_equal(loaded.predict(X_syn), labels)


def test_modular_task_packages_and_dimensionality_helpers() -> None:
    from hotel_ml.pipeline import (
        run_all,
        train_classification_models,
        train_clustering_models,
        train_regression_models,
    )
    from hotel_ml.tasks import (
        EMeansClustering,
        compare_classification_representations,
        compute_pca_variance_profile,
    )

    assert callable(run_all)
    assert callable(train_regression_models)
    assert callable(train_classification_models)
    assert callable(train_clustering_models)
    assert EMeansClustering is not None

    ds = load_task_datasets("classification")
    x_tr = ds.X_train.iloc[::50].reset_index(drop=True)
    y_tr = ds.y_train.iloc[::50].reset_index(drop=True)
    x_va = ds.X_val.iloc[::25].reset_index(drop=True)
    y_va = ds.y_val.iloc[::25].reset_index(drop=True)

    pca_profile = compute_pca_variance_profile(x_tr, min_agent_frequency=20)
    assert 1 <= pca_profile["n_components_90"] <= pca_profile["n_components_95"] <= pca_profile["n_features"]

    dr_df = compare_classification_representations(
        x_tr, y_tr, x_va, y_va, min_agent_frequency=20, pca_variance=0.95
    )
    assert list(dr_df["representation"]) == ["original", "pca_95", "lda_1d"]
    assert dr_df.loc[dr_df["representation"] == "lda_1d", "n_components"].iloc[0] == 1
    assert np.all(np.isfinite(dr_df["roc_auc"]))


def test_tabm_mlp_pipeline_smoke_and_joblib_roundtrip(tmp_path: Path) -> None:
    from hotel_ml.tasks.classification.mlp_models import (
        RichBookingFeatures,
        TabularMLPClassifier,
        build_mlp_preprocessor,
    )

    ds = load_task_datasets("classification")
    x_tr = ds.X_train.iloc[::50].reset_index(drop=True)
    y_tr = ds.y_train.iloc[::50].astype(int).to_numpy()
    x_va = ds.X_val.iloc[::50].reset_index(drop=True)

    pipe = Pipeline([
        ("prep", build_mlp_preprocessor(use_ple=False, use_target_enc=False, min_agent_frequency=10)),
        (
            "model",
            TabularMLPClassifier(
                arch="tabm",
                width=32,
                n_layers=2,
                dropout=0.1,
                batch_size=128,
                epochs=2,
                k_ensemble=4,
                n_cont_features=len(RichBookingFeatures.NUMERIC_COLS),
                swa_last_k=1,
                device="cpu",
                random_state=42,
            ),
        ),
    ])
    pipe.fit(x_tr, y_tr)
    probs = pipe.predict_proba(x_va)
    assert probs.shape == (len(x_va), 2)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    artifact = tmp_path / "tabm_smoke.joblib"
    joblib.dump(pipe, artifact)
    loaded = joblib.load(artifact)
    np.testing.assert_allclose(loaded.predict_proba(x_va), probs, atol=1e-6)



