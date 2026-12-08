"""Code-first registry of deployable models, champions, and evaluation metrics.

To add, remove, or promote a model in the app:
1. Add or remove a ModelSpec entry in MODEL_REGISTRY below.
2. Set is_champion=True on exactly one model per task.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from hotel_ml.config import get_artifacts_dir, get_outputs_dir, get_tables_dir


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing one trainable and deployable model artifact."""

    model_id: str
    task: str
    display_name: str
    model_family: str
    artifact_filename: str
    log_run_id: str
    description: str
    is_champion: bool = False


MODEL_REGISTRY: dict[str, tuple[ModelSpec, ...]] = {
    "regression": (
        ModelSpec(
            model_id="hybrid_ridge_xgb",
            task="regression",
            display_name="Hybrid Ridge + XGBoost",
            model_family="Hybrid(Ridge+XGB)",
            artifact_filename="hybrid_ridge_xgb_model.joblib",
            log_run_id="Run1_Tuned_Hybrid",
            description="Stage 1 Ridge (alpha=200) linear inflation trend plus Stage 2 XGBoost residuals.",
            is_champion=True,
        ),
        ModelSpec(
            model_id="ridge",
            task="regression",
            display_name="Ridge Regression (alpha=50)",
            model_family="Linear/Ridge",
            artifact_filename="ridge_model.joblib",
            log_run_id="Run2_Tuned_Ridge",
            description="Regularized linear baseline with ArrivalDateYear, cyclical calendar, and ratios.",
        ),
        ModelSpec(
            model_id="random_forest",
            task="regression",
            display_name="Random Forest Regressor",
            model_family="RandomForest",
            artifact_filename="rf_model.joblib",
            log_run_id="Run3_RawTree_Unweighted",
            description="150-tree Random Forest on cyclical calendar proxies and booking-time ratios.",
        ),
        ModelSpec(
            model_id="xgboost",
            task="regression",
            display_name="XGBoost Regressor",
            model_family="XGBoost",
            artifact_filename="xgb_model.joblib",
            log_run_id="Run2_RawTree_Unweighted",
            description="Regularized gradient-boosted trees on cyclical calendar features without Year.",
        ),
        ModelSpec(
            model_id="mlp",
            task="regression",
            display_name="MLP Neural Regressor",
            model_family="MLP",
            artifact_filename="mlp_model.joblib",
            log_run_id="Run1_Tuned_MLP",
            description="Single-hidden-layer ReLU neural network (128 units, alpha=50) with scaled numerics.",
        ),
    ),
    "classification": (
        ModelSpec(
            model_id="xgboost_balanced",
            task="classification",
            display_name="XGBoost Run 2 Balanced (spw=1.41)",
            model_family="XGBoost",
            artifact_filename="xgboost_champion_model.joblib",
            log_run_id="Run2_Tuned_XGB_Balanced",
            description="Slow-LR regularized XGBoost with class-balanced scale_pos_weight for strong recall.",
            is_champion=True,
        ),
        ModelSpec(
            model_id="xgboost_calibrated",
            task="classification",
            display_name="XGBoost Run 2 Calibrated (spw=1.0)",
            model_family="XGBoost",
            artifact_filename="xgboost_calibrated_model.joblib",
            log_run_id="Run2_Tuned_XGB_SPW1",
            description="Unweighted XGBoost Run 2 tuned for well-calibrated probabilities (low ECE).",
        ),
        ModelSpec(
            model_id="random_forest",
            task="classification",
            display_name="Random Forest (balanced_subsample)",
            model_family="RandomForest",
            artifact_filename="rf_clf_model.joblib",
            log_run_id="Run1_Tuned_RF",
            description="300-tree depth-12 Random Forest weighted with balanced_subsample.",
        ),
        ModelSpec(
            model_id="mlp",
            task="classification",
            display_name="MLP Neural Classifier",
            model_family="MLP",
            artifact_filename="mlp_clf_model.joblib",
            log_run_id="Run1_Tuned_MLP",
            description="Scaled 128-unit ReLU neural network trained with L2 alpha=0.5.",
        ),
        ModelSpec(
            model_id="mlp_tabm",
            task="classification",
            display_name="TabM + PLR Neural Network (k=16)",
            model_family="MLP",
            artifact_filename="mlp_tabm_clf_model.joblib",
            log_run_id="Run2_ColabOptuna_TabM_PLR",
            description="ICLR 2025 BatchEnsemble MLP (k=24) with Periodic PLR embeddings, RealMLPScaler, and SWA.",
        ),
        ModelSpec(
            model_id="bagging",
            task="classification",
            display_name="Bagged Decision Trees",
            model_family="Bagging",
            artifact_filename="bagging_clf_model.joblib",
            log_run_id="Run1_Tuned_Bagging",
            description="200 depth-10 decision trees aggregated via subsampled bootstrap bagging.",
        ),
        ModelSpec(
            model_id="logreg",
            task="classification",
            display_name="Logistic Regression (L2)",
            model_family="LogReg",
            artifact_filename="logreg_clf_model.joblib",
            log_run_id="Run1_Tuned_LogReg",
            description="Scaled linear logistic classifier (C=10, no ArrivalDateYear).",
        ),
        ModelSpec(
            model_id="knn",
            task="classification",
            display_name="K-Nearest Neighbors (k=101)",
            model_family="KNN",
            artifact_filename="knn_clf_model.joblib",
            log_run_id="Run1_Tuned_KNN",
            description="Distance-weighted Manhattan k-NN classifier on scaled booking features.",
        ),
    ),
    "clustering": (
        ModelSpec(
            model_id="kmeans",
            task="clustering",
            display_name="K-Means (k=6, PCA 90%)",
            model_family="KMeans",
            artifact_filename="kmeans_champion_model.joblib",
            log_run_id="Run1_Tuned_KMeans",
            description="6 granular unsupervised booking clusters fit on PCA 90% (9 components).",
            is_champion=True,
        ),
        ModelSpec(
            model_id="gmm",
            task="clustering",
            display_name="Gaussian Mixture (k=3, tied PCA 90%)",
            model_family="GMM",
            artifact_filename="gmm_champion_model.joblib",
            log_run_id="Run1_Tuned_GMM",
            description="3 soft-assignment macro segments with tied covariance matrices on PCA 90%.",
        ),
        ModelSpec(
            model_id="emeans",
            task="clustering",
            display_name="EMeans EMA Clustering (k=2, PCA 90%)",
            model_family="EMeans",
            artifact_filename="emeans_model.joblib",
            log_run_id="Run1_Tuned_EMeans",
            description="Custom mini-batch exponential moving average centroid clustering (cosine LR).",
        ),
    ),
}


def get_models(task: str) -> list[ModelSpec]:
    """Return all registered ModelSpec entries for a task."""
    if task not in MODEL_REGISTRY:
        raise KeyError(f"Unknown task: {task}")
    return list(MODEL_REGISTRY[task])


def get_model(task: str, model_id: str) -> ModelSpec:
    """Return the ModelSpec matching (task, model_id)."""
    for spec in get_models(task):
        if spec.model_id == model_id:
            return spec
    raise KeyError(f"Unknown model_id '{model_id}' for task '{task}'")


def get_champion(task: str) -> ModelSpec:
    """Return the ModelSpec marked as champion for a task."""
    specs = get_models(task)
    return next((s for s in specs if s.is_champion), specs[0])


def get_artifact_path(spec: ModelSpec) -> Path:
    """Return the on-disk .joblib path for a ModelSpec."""
    return get_artifacts_dir(spec.task) / spec.artifact_filename


def _clean_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def get_model_metrics(task: str, model_id: str) -> dict[str, Any]:
    """Return evaluation metrics for (task, model_id) from runtime outputs or logs."""
    spec = get_model(task, model_id)
    metrics: dict[str, Any] = {}

    log_path = get_tables_dir() / f"{task}_iteration_log.csv"
    if log_path.exists():
        log_df = pd.read_csv(log_path)
        sub = log_df[log_df["run_id"] == spec.log_run_id]
        if not sub.empty:
            row = sub.iloc[0]
            if task == "regression":
                raw = {"mae": row.get("test_mae"), "rmse": row.get("test_rmse"), "r2": row.get("test_r2")}
            elif task == "classification":
                raw = {
                    "accuracy": row.get("test_accuracy"),
                    "balanced_accuracy": row.get("test_balanced_accuracy"),
                    "precision": row.get("test_precision"),
                    "recall": row.get("test_recall"),
                    "f1": row.get("test_f1"),
                    "roc_auc": row.get("test_roc_auc"),
                    "pr_auc": row.get("test_pr_auc"),
                }
            else:
                raw = {
                    "n_clusters": int(row["n_clusters"]) if pd.notna(row.get("n_clusters")) else None,
                    "silhouette": row.get("silhouette"),
                    "davies_bouldin": row.get("davies_bouldin"),
                    "calinski_harabasz": row.get("calinski_harabasz"),
                }
            metrics.update({k: v for k, v in ((k, _clean_float(val)) for k, val in raw.items()) if v is not None})

    if task == "clustering":
        audit_path = get_tables_dir() / "clustering_winner_audit.csv"
        if audit_path.exists():
            audit_df = pd.read_csv(audit_path)
            sub = audit_df[audit_df["model"].astype(str).str.lower().str.startswith(model_id)]
            if not sub.empty:
                r = sub.iloc[0]
                for col in ("adr_spread_eur", "cancel_spread_pp", "mean_max_prob"):
                    val = _clean_float(r.get(col))
                    if val is not None:
                        metrics[col] = val

    json_path = get_outputs_dir(task) / "model_metrics.json"
    if json_path.exists():
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(saved.get(model_id), dict):
            metrics.update(saved[model_id])

    return metrics


__all__ = [
    "MODEL_REGISTRY",
    "ModelSpec",
    "get_artifact_path",
    "get_champion",
    "get_model",
    "get_model_metrics",
    "get_models",
]
