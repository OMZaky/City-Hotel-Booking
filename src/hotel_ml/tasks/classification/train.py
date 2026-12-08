"""Training pipelines for all registered Task B (IsCanceled) classifiers."""

from __future__ import annotations

import gc
import json
from collections.abc import Iterable
from typing import Any

import joblib
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from hotel_ml.config import get_figures_dir, get_outputs_dir
from hotel_ml.data import load_task_datasets
from hotel_ml.evaluation import (
    evaluate_classification,
    plot_confusion_matrix,
    plot_roc_pr_curves,
    write_json,
)
from hotel_ml.preprocessing import build_supervised_preprocessor
from hotel_ml.registry import get_artifact_path, get_model, get_models
from hotel_ml.tasks.classification.mlp_models import (
    HybridTabMXGBClassifier,
    RichBookingFeatures,
    TabularMLPClassifier,
    build_mlp_preprocessor,
)


def _build_xgb_clf_pipeline(scale_pos_weight: float) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "prep",
                build_supervised_preprocessor(
                    include_arrival_year=False,
                    include_arrival_month=True,
                    add_cyclical_calendar=False,
                    add_stay_guest_ratios=False,
                    scale_numeric=False,
                    sparse_output=False,
                    min_agent_frequency=20,
                    min_low_card_frequency=5,
                ),
            ),
            (
                "model",
                XGBClassifier(
                    n_estimators=1200,
                    learning_rate=0.008,
                    max_depth=5,
                    min_child_weight=8,
                    subsample=0.75,
                    colsample_bytree=0.75,
                    reg_alpha=0.1,
                    reg_lambda=8.0,
                    gamma=0.1,
                    scale_pos_weight=scale_pos_weight,
                    tree_method="hist",
                    device="cpu",
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def build_classification_model(model_id: str, *, scale_pos_weight: float = 1.41) -> Pipeline:
    """Construct the tuned classification pipeline for model_id (no ArrivalDateYear)."""
    if model_id == "xgboost_balanced":
        return _build_xgb_clf_pipeline(scale_pos_weight)
    if model_id == "xgboost_calibrated":
        return _build_xgb_clf_pipeline(1.0)
    if model_id == "random_forest":
        return Pipeline(
            steps=[
                (
                    "prep",
                    build_supervised_preprocessor(
                        include_arrival_year=False,
                        include_arrival_month=True,
                        add_cyclical_calendar=False,
                        add_stay_guest_ratios=False,
                        scale_numeric=False,
                        sparse_output=False,
                        min_agent_frequency=10,
                        min_low_card_frequency=5,
                    ),
                ),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=12,
                        min_samples_leaf=1,
                        max_features=0.5,
                        class_weight="balanced_subsample",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    if model_id == "mlp":
        return Pipeline(
            steps=[
                (
                    "prep",
                    build_supervised_preprocessor(
                        include_arrival_year=False,
                        include_arrival_month=True,
                        add_cyclical_calendar=True,
                        add_stay_guest_ratios=True,
                        scale_numeric=True,
                        sparse_output=False,
                        min_agent_frequency=25,
                        min_low_card_frequency=5,
                    ),
                ),
                (
                    "model",
                    MLPClassifier(
                        hidden_layer_sizes=(128,),
                        activation="relu",
                        alpha=0.5,
                        learning_rate_init=5e-4,
                        batch_size=128,
                        max_iter=60,
                        early_stopping=True,
                        random_state=42,
                    ),
                ),
            ]
        )
    if model_id == "mlp_tabm":
        return Pipeline(
            steps=[
                (
                    "prep",
                    build_mlp_preprocessor(
                        use_ple=False,
                        use_target_enc=True,
                        min_agent_frequency=20,
                        min_interaction_frequency=30,
                    ),
                ),
                (
                    "model",
                    TabularMLPClassifier(
                        arch="tabm",
                        width=128,
                        n_layers=3,
                        dropout=0.31470067420386955,
                        lr=0.0019474567621559778,
                        weight_decay=0.0012326403640344475,
                        batch_size=512,
                        epochs=14,
                        label_smoothing=0.02,
                        pos_weight=1.0,
                        k_ensemble=24,
                        n_cont_features=len(RichBookingFeatures.NUMERIC_COLS),
                        swa_last_k=4,
                        device="auto",
                        random_state=42,
                    ),
                ),
            ]
        )
    if model_id == "hybrid_tabm_xgb":
        return Pipeline(
            steps=[
                (
                    "model",
                    HybridTabMXGBClassifier(
                        mode="logit_blend",
                        w_tabm=0.55,
                        w_xgb=0.45,
                        tabm_pos_weight=1.0,
                        xgb_scale_pos_weight=1.0,
                        device="auto",
                        random_state=42,
                    ),
                )
            ]
        )
    if model_id == "bagging":
        return Pipeline(
            steps=[
                (
                    "prep",
                    build_supervised_preprocessor(
                        include_arrival_year=False,
                        include_arrival_month=True,
                        add_cyclical_calendar=False,
                        add_stay_guest_ratios=False,
                        scale_numeric=False,
                        sparse_output=False,
                        min_agent_frequency=50,
                        min_low_card_frequency=5,
                    ),
                ),
                (
                    "model",
                    BaggingClassifier(
                        estimator=DecisionTreeClassifier(
                            max_depth=10,
                            min_samples_leaf=5,
                            random_state=42,
                        ),
                        n_estimators=200,
                        max_samples=0.5,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    if model_id == "logreg":
        return Pipeline(
            steps=[
                (
                    "prep",
                    build_supervised_preprocessor(
                        include_arrival_year=False,
                        include_arrival_month=True,
                        add_cyclical_calendar=True,
                        add_stay_guest_ratios=True,
                        scale_numeric=True,
                        sparse_output=False,
                        min_agent_frequency=25,
                        min_low_card_frequency=5,
                    ),
                ),
                ("model", LogisticRegression(C=10.0, max_iter=1000, random_state=42)),
            ]
        )
    if model_id == "knn":
        return Pipeline(
            steps=[
                (
                    "prep",
                    build_supervised_preprocessor(
                        include_arrival_year=False,
                        include_arrival_month=True,
                        add_cyclical_calendar=False,
                        add_stay_guest_ratios=False,
                        scale_numeric=True,
                        sparse_output=False,
                        min_agent_frequency=50,
                        min_low_card_frequency=5,
                    ),
                ),
                (
                    "model",
                    KNeighborsClassifier(
                        n_neighbors=101,
                        weights="distance",
                        metric="manhattan",
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    raise KeyError(f"Unknown classification model_id: {model_id}")


def train_classification_models(model_ids: Iterable[str] | None = None) -> dict[str, Any]:
    """Train selected classification models on final_train, evaluate on test, and export artifacts."""
    selected = (
        list(model_ids)
        if model_ids is not None
        else [s.model_id for s in get_models("classification")]
    )
    ds = load_task_datasets("classification")
    y_ft = ds.y_final_train.astype(int).to_numpy()
    y_te = ds.y_test.astype(int).to_numpy()
    spw = float((y_ft == 0).sum() / (y_ft == 1).sum())

    out_dir = get_outputs_dir("classification")
    metrics_path = out_dir / "model_metrics.json"
    all_metrics: dict[str, Any] = (
        json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    )
    trained_results: dict[str, Any] = {}
    roc_curves: dict[str, tuple[Any, Any]] = {}

    for mid in selected:
        spec = get_model("classification", mid)
        est = build_classification_model(mid, scale_pos_weight=spw)
        est.fit(ds.X_final_train, y_ft)
        prob = est.predict_proba(ds.X_test)[:, 1]
        pred = (prob >= 0.50).astype(int)
        metrics = evaluate_classification(y_te, pred, prob)

        art_path = get_artifact_path(spec)
        joblib.dump(est, art_path)
        del est
        gc.collect()

        all_metrics[mid] = metrics
        trained_results[mid] = {
            "model": spec.display_name,
            "metrics": metrics,
            "artifact": str(art_path),
        }

        if mid == "xgboost_balanced":
            plot_confusion_matrix(
                confusion_matrix(y_te, pred),
                title="XGBoost Balanced Test Confusion Matrix (t=0.50)",
                save_path=get_figures_dir() / "clf_xgb_confusion_matrix.png",
            )
            roc_curves[f"XGBoost Balanced (spw={spw:.2f})"] = (y_te, prob)
        elif mid == "xgboost_calibrated":
            roc_curves["XGBoost Calibrated (spw=1.0)"] = (y_te, prob)

    if roc_curves:
        plot_roc_pr_curves(
            roc_curves,
            title="Classification XGBoost Champions",
            save_path=get_figures_dir() / "clf_xgb_roc_pr.png",
        )

    write_json(metrics_path, all_metrics)
    return trained_results
