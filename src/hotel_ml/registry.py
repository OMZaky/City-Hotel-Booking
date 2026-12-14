import json
from dataclasses import dataclass

import pandas as pd

from hotel_ml.config import get_artifacts_dir, get_outputs_dir, get_tables_dir


@dataclass
class ModelSpec:
    model_id: str
    task: str
    display_name: str
    model_family: str
    artifact_filename: str
    log_run_id: str
    description: str
    is_champion: bool = False


MODEL_REGISTRY = {
    "regression": (
        ModelSpec(
            "hybrid_ridge_xgb", "regression", "Hybrid Ridge + XGBoost", "Hybrid(Ridge+XGB)",
            "hybrid_ridge_xgb_model.joblib", "Run1_Tuned_Hybrid",
            "Stage 1 Ridge (alpha=200) linear inflation trend plus Stage 2 XGBoost residuals.",
            is_champion=True,
        ),
        ModelSpec(
            "ridge", "regression", "Ridge Regression (alpha=50)", "Linear/Ridge",
            "ridge_model.joblib", "Run2_Tuned_Ridge",
            "Regularized linear baseline with ArrivalDateYear, cyclical calendar, and ratios.",
        ),
        ModelSpec(
            "random_forest", "regression", "Random Forest Regressor", "RandomForest",
            "rf_model.joblib", "Run3_RawTree_Unweighted",
            "150-tree Random Forest on cyclical calendar proxies and booking-time ratios.",
        ),
        ModelSpec(
            "xgboost", "regression", "XGBoost Regressor", "XGBoost",
            "xgb_model.joblib", "Run2_RawTree_Unweighted",
            "Regularized gradient-boosted trees on cyclical calendar features without Year.",
        ),
        ModelSpec(
            "mlp", "regression", "MLP Neural Regressor", "MLP",
            "mlp_model.joblib", "Run1_Tuned_MLP",
            "Single-hidden-layer ReLU neural network (128 units, alpha=50) with scaled numerics.",
        ),
    ),
    "classification": (
        ModelSpec(
            "xgboost_balanced", "classification", "XGBoost Run 2 Balanced (spw=1.41)", "XGBoost",
            "xgboost_champion_model.joblib", "Run2_Tuned_XGB_Balanced",
            "Slow-LR regularized XGBoost with class-balanced scale_pos_weight for strong recall.",
            is_champion=True,
        ),
        ModelSpec(
            "xgboost_calibrated", "classification", "XGBoost Run 2 Calibrated (spw=1.0)", "XGBoost",
            "xgboost_calibrated_model.joblib", "Run2_Tuned_XGB_SPW1",
            "Unweighted XGBoost Run 2 tuned for well-calibrated probabilities (low ECE).",
        ),
        ModelSpec(
            "random_forest", "classification", "Random Forest (balanced_subsample)", "RandomForest",
            "rf_clf_model.joblib", "Run1_Tuned_RF",
            "300-tree depth-12 Random Forest weighted with balanced_subsample.",
        ),
        ModelSpec(
            "mlp", "classification", "MLP Neural Classifier", "MLP",
            "mlp_clf_model.joblib", "Run1_Tuned_MLP",
            "Scaled 128-unit ReLU neural network trained with L2 alpha=0.5.",
        ),
        ModelSpec(
            "bagging", "classification", "Bagged Decision Trees", "Bagging",
            "bagging_clf_model.joblib", "Run1_Tuned_Bagging",
            "200 depth-10 decision trees aggregated via subsampled bootstrap bagging.",
        ),
        ModelSpec(
            "logreg", "classification", "Logistic Regression (L2)", "LogReg",
            "logreg_clf_model.joblib", "Run1_Tuned_LogReg",
            "Scaled linear logistic classifier (C=10, no ArrivalDateYear).",
        ),
        ModelSpec(
            "knn", "classification", "K-Nearest Neighbors (k=101)", "KNN",
            "knn_clf_model.joblib", "Run1_Tuned_KNN",
            "Distance-weighted Manhattan k-NN classifier on scaled booking features.",
        ),
    ),
    "clustering": (
        ModelSpec(
            "kmeans", "clustering", "K-Means (k=6, PCA 90%)", "KMeans",
            "kmeans_champion_model.joblib", "Run1_Tuned_KMeans",
            "6 granular unsupervised booking clusters fit on PCA 90% (9 components).",
            is_champion=True,
        ),
        ModelSpec(
            "gmm", "clustering", "Gaussian Mixture (k=3, tied PCA 90%)", "GMM",
            "gmm_champion_model.joblib", "Run1_Tuned_GMM",
            "3 soft-assignment macro segments with tied covariance matrices on PCA 90%.",
        ),
    ),
}

_METRIC_COLS = {
    "regression": {"mae": "test_mae", "rmse": "test_rmse", "r2": "test_r2"},
    "classification": {
        "accuracy": "test_accuracy",
        "balanced_accuracy": "test_balanced_accuracy",
        "precision": "test_precision",
        "recall": "test_recall",
        "f1": "test_f1",
        "roc_auc": "test_roc_auc",
        "pr_auc": "test_pr_auc",
    },
    "clustering": {
        "n_clusters": "n_clusters",
        "silhouette": "silhouette",
        "davies_bouldin": "davies_bouldin",
        "calinski_harabasz": "calinski_harabasz",
    },
}


def get_models(task):
    return list(MODEL_REGISTRY[task])


def get_model(task, model_id):
    for spec in MODEL_REGISTRY[task]:
        if spec.model_id == model_id:
            return spec
    raise ValueError(f"Unknown model '{model_id}' for task '{task}'")


def get_champion(task):
    specs = MODEL_REGISTRY[task]
    for spec in specs:
        if spec.is_champion:
            return spec
    return specs[0]


def get_artifact_path(spec):
    return get_artifacts_dir(spec.task) / spec.artifact_filename


def get_model_metrics(task, model_id):
    spec = get_model(task, model_id)
    metrics = {}

    log_path = get_tables_dir() / f"{task}_iteration_log.csv"
    if log_path.exists():
        df = pd.read_csv(log_path)
        sub = df[df["run_id"] == spec.log_run_id]
        if not sub.empty:
            row = sub.iloc[0]
            for out_key, col in _METRIC_COLS[task].items():
                val = row.get(col)
                if pd.notna(val):
                    if out_key == "n_clusters":
                        metrics[out_key] = int(val)
                    else:
                        metrics[out_key] = float(val)

    if task == "clustering":
        audit_path = get_tables_dir() / "clustering_winner_audit.csv"
        if audit_path.exists():
            audit_df = pd.read_csv(audit_path)
            sub = audit_df[audit_df["model"].astype(str).str.lower().str.startswith(model_id)]
            if not sub.empty:
                r = sub.iloc[0]
                for col in ("adr_spread_eur", "cancel_spread_pp", "mean_max_prob"):
                    if pd.notna(r.get(col)):
                        metrics[col] = float(r[col])

    json_path = get_outputs_dir(task) / "model_metrics.json"
    if json_path.exists():
        with open(json_path) as f:
            saved = json.load(f)
        if isinstance(saved.get(model_id), dict):
            metrics.update(saved[model_id])

    return metrics
