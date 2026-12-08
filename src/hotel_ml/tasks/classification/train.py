"""Champion training pipeline for Task B: booking cancellation classification."""

from __future__ import annotations

import joblib
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from hotel_ml.config import get_artifacts_dir, get_figures_dir, get_outputs_dir
from hotel_ml.data import load_task_datasets
from hotel_ml.evaluation import (
    evaluate_classification,
    plot_confusion_matrix,
    plot_roc_pr_curves,
    write_json,
)
from hotel_ml.preprocessing import build_supervised_preprocessor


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
                    drop_collinear_totals=False,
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


def train_classification_champion() -> dict:
    """Fit balanced and calibrated XGBoost classifiers on final_train and evaluate on test."""
    ds = load_task_datasets("classification")
    y_ft = ds.y_final_train.astype(int).to_numpy()
    y_te = ds.y_test.astype(int).to_numpy()
    spw = float((y_ft == 0).sum() / (y_ft == 1).sum())

    bal_model = _build_xgb_clf_pipeline(spw)
    cal_model = _build_xgb_clf_pipeline(1.0)
    bal_model.fit(ds.X_final_train, y_ft)
    cal_model.fit(ds.X_final_train, y_ft)

    prob_bal = bal_model.predict_proba(ds.X_test)[:, 1]
    pred_bal = (prob_bal >= 0.50).astype(int)
    metrics_bal = evaluate_classification(y_te, pred_bal, prob_bal)

    prob_cal = cal_model.predict_proba(ds.X_test)[:, 1]
    pred_cal = (prob_cal >= 0.50).astype(int)
    metrics_cal = evaluate_classification(y_te, pred_cal, prob_cal)

    art_dir = get_artifacts_dir("classification")
    bal_path = art_dir / "xgboost_champion_model.joblib"
    cal_path = art_dir / "xgboost_calibrated_model.joblib"
    joblib.dump(bal_model, bal_path)
    joblib.dump(cal_model, cal_path)

    fig_dir = get_figures_dir()
    plot_confusion_matrix(
        confusion_matrix(y_te, pred_bal),
        title="XGBoost Balanced Test Confusion Matrix (t=0.50)",
        save_path=fig_dir / "clf_xgb_confusion_matrix.png",
    )
    plot_roc_pr_curves(
        {
            f"XGBoost Balanced (spw={spw:.2f})": (y_te, prob_bal),
            "XGBoost Calibrated (spw=1.0)": (y_te, prob_cal),
        },
        title="Classification XGBoost Champions",
        save_path=fig_dir / "clf_xgb_roc_pr.png",
    )

    out_path = get_outputs_dir("classification") / "champion_metrics.json"
    summary = {
        "balanced_metrics": metrics_bal,
        "calibrated_metrics": metrics_cal,
        "scale_pos_weight": round(spw, 4),
        "artifacts": {"balanced": str(bal_path), "calibrated": str(cal_path)},
    }
    write_json(out_path, summary)
    return summary
