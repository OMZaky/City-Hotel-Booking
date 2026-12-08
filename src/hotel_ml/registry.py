"""Central registry of deployable models, GUI selections, and metric lookups."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from hotel_ml.config import (
    get_artifacts_dir,
    get_outputs_dir,
    get_project_root,
    get_tables_dir,
)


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
    supports_proba: bool = False
    supports_components: bool = False
    default_champion: bool = False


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
            supports_components=True,
            default_champion=True,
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
            supports_proba=True,
            default_champion=True,
        ),
        ModelSpec(
            model_id="xgboost_calibrated",
            task="classification",
            display_name="XGBoost Run 2 Calibrated (spw=1.0)",
            model_family="XGBoost",
            artifact_filename="xgboost_calibrated_model.joblib",
            log_run_id="Run2_Tuned_XGB_SPW1",
            description="Unweighted XGBoost Run 2 tuned for well-calibrated probabilities (low ECE).",
            supports_proba=True,
        ),
        ModelSpec(
            model_id="random_forest",
            task="classification",
            display_name="Random Forest (balanced_subsample)",
            model_family="RandomForest",
            artifact_filename="rf_clf_model.joblib",
            log_run_id="Run1_Tuned_RF",
            description="300-tree depth-12 Random Forest weighted with balanced_subsample.",
            supports_proba=True,
        ),
        ModelSpec(
            model_id="mlp",
            task="classification",
            display_name="MLP Neural Classifier",
            model_family="MLP",
            artifact_filename="mlp_clf_model.joblib",
            log_run_id="Run1_Tuned_MLP",
            description="Scaled 128-unit ReLU neural network trained with L2 alpha=0.5.",
            supports_proba=True,
        ),
        ModelSpec(
            model_id="bagging",
            task="classification",
            display_name="Bagged Decision Trees",
            model_family="Bagging",
            artifact_filename="bagging_clf_model.joblib",
            log_run_id="Run1_Tuned_Bagging",
            description="200 depth-10 decision trees aggregated via subsampled bootstrap bagging.",
            supports_proba=True,
        ),
        ModelSpec(
            model_id="logreg",
            task="classification",
            display_name="Logistic Regression (L2)",
            model_family="LogReg",
            artifact_filename="logreg_clf_model.joblib",
            log_run_id="Run1_Tuned_LogReg",
            description="Scaled linear logistic classifier (C=10, no ArrivalDateYear).",
            supports_proba=True,
        ),
        ModelSpec(
            model_id="knn",
            task="classification",
            display_name="K-Nearest Neighbors (k=101)",
            model_family="KNN",
            artifact_filename="knn_clf_model.joblib",
            log_run_id="Run1_Tuned_KNN",
            description="Distance-weighted Manhattan k-NN classifier on scaled booking features.",
            supports_proba=True,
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
            default_champion=True,
        ),
        ModelSpec(
            model_id="gmm",
            task="clustering",
            display_name="Gaussian Mixture (k=3, tied PCA 90%)",
            model_family="GMM",
            artifact_filename="gmm_champion_model.joblib",
            log_run_id="Run1_Tuned_GMM",
            description="3 soft-assignment macro segments with tied covariance matrices on PCA 90%.",
            supports_proba=True,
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

LEGACY_KEY_MAP: dict[str, tuple[str, str | None]] = {
    "regression": ("regression", None),
    "classification_balanced": ("classification", "xgboost_balanced"),
    "classification_calibrated": ("classification", "xgboost_calibrated"),
    "clustering_kmeans": ("clustering", "kmeans"),
    "clustering_gmm": ("clustering", "gmm"),
}


def get_models_for_task(task: str) -> list[ModelSpec]:
    """Return ordered registered ModelSpec entries for a valid task."""
    if task not in MODEL_REGISTRY:
        raise KeyError(f"Unknown task: {task}")
    return list(MODEL_REGISTRY[task])


def get_model_spec(task: str, model_id: str) -> ModelSpec:
    """Return the ModelSpec matching (task, model_id)."""
    for spec in get_models_for_task(task):
        if spec.model_id == model_id:
            return spec
    raise KeyError(f"Unknown model_id '{model_id}' for task '{task}'")


def get_artifact_path(spec: ModelSpec) -> Path:
    """Return the on-disk .joblib path for a ModelSpec."""
    return get_artifacts_dir(spec.task) / spec.artifact_filename


def default_gui_selection() -> dict[str, dict[str, Any]]:
    """Return the fallback champion and displayed-model mapping from the registry."""
    champions: dict[str, str] = {}
    displayed: dict[str, list[str]] = {}
    for task, specs in MODEL_REGISTRY.items():
        champ = next((s.model_id for s in specs if s.default_champion), specs[0].model_id)
        champions[task] = champ
        displayed[task] = [s.model_id for s in specs]
    return {"champions": champions, "displayed_models": displayed}


def _gui_config_path(config_path: Path | None = None) -> Path:
    return config_path if config_path is not None else get_project_root() / "configs" / "gui_models.yaml"


def load_gui_selection(config_path: Path | None = None) -> dict[str, Any]:
    """Load validated champion and displayed-model selections from YAML."""
    defaults = default_gui_selection()
    path = _gui_config_path(config_path)
    if not path.exists():
        return defaults

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw_champs = raw.get("champions") or {}
    raw_disp = raw.get("displayed_models") or {}

    champions: dict[str, str] = {}
    displayed: dict[str, list[str]] = {}
    for task, specs in MODEL_REGISTRY.items():
        valid_ids = {s.model_id for s in specs}
        disp_list = [m for m in raw_disp.get(task, defaults["displayed_models"][task]) if m in valid_ids]
        if not disp_list:
            disp_list = list(defaults["displayed_models"][task])
        champ = raw_champs.get(task, defaults["champions"][task])
        if champ not in valid_ids:
            champ = defaults["champions"][task]
        if champ not in disp_list:
            disp_list = [champ, *disp_list]
        champions[task] = champ
        displayed[task] = disp_list

    return {"champions": champions, "displayed_models": displayed}


def save_gui_selection(selection: dict[str, Any], config_path: Path | None = None) -> dict[str, Any]:
    """Validate and persist GUI champion and displayed-model selections to YAML."""
    defaults = default_gui_selection()
    champions: dict[str, str] = {}
    displayed: dict[str, list[str]] = {}
    raw_champs = selection.get("champions") or {}
    raw_disp = selection.get("displayed_models") or {}

    for task, specs in MODEL_REGISTRY.items():
        valid_ids = {s.model_id for s in specs}
        disp_list = [m for m in raw_disp.get(task, defaults["displayed_models"][task]) if m in valid_ids]
        if not disp_list:
            disp_list = [defaults["champions"][task]]
        champ = raw_champs.get(task, disp_list[0])
        if champ not in valid_ids:
            champ = defaults["champions"][task]
        if champ not in disp_list:
            disp_list = [champ, *disp_list]
        champions[task] = champ
        displayed[task] = disp_list

    cleaned = {"champions": champions, "displayed_models": displayed}
    path = _gui_config_path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "# Active GUI champion and visible model selections (editable in app/views/artifacts_pipeline.py)\n"
    path.write_text(header + yaml.safe_dump(cleaned, sort_keys=False), encoding="utf-8")
    return cleaned


def resolve_legacy_key(key: str, *, selection: dict[str, Any] | None = None) -> tuple[str, str]:
    """Map legacy predictor keys (e.g. 'regression') to (task, model_id)."""
    if key in LEGACY_KEY_MAP:
        task, explicit_id = LEGACY_KEY_MAP[key]
        if explicit_id is not None:
            return task, explicit_id
        sel = selection if selection is not None else load_gui_selection()
        return task, sel["champions"][task]
    raise KeyError(f"Unknown artifact key: {key}")


def _clean_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def load_task_metrics(task: str) -> dict[str, dict[str, Any]]:
    """Return metrics per model_id from runtime outputs with iteration-log fallback."""
    specs = get_models_for_task(task)
    metrics_by_id: dict[str, dict[str, Any]] = {}

    log_path = get_tables_dir() / f"{task}_iteration_log.csv"
    if log_path.exists():
        log_df = pd.read_csv(log_path)
        for spec in specs:
            sub = log_df[log_df["run_id"] == spec.log_run_id]
            if sub.empty:
                continue
            row = sub.iloc[0]
            if task == "regression":
                metrics_by_id[spec.model_id] = {
                    k: v
                    for k, v in {
                        "mae": _clean_float(row.get("test_mae")),
                        "rmse": _clean_float(row.get("test_rmse")),
                        "r2": _clean_float(row.get("test_r2")),
                        "val_r2": _clean_float(row.get("val_r2")),
                        "source": "iteration_log",
                    }.items()
                    if v is not None
                }
            elif task == "classification":
                metrics_by_id[spec.model_id] = {
                    k: v
                    for k, v in {
                        "accuracy": _clean_float(row.get("test_accuracy")),
                        "balanced_accuracy": _clean_float(row.get("test_balanced_accuracy")),
                        "precision": _clean_float(row.get("test_precision")),
                        "recall": _clean_float(row.get("test_recall")),
                        "f1": _clean_float(row.get("test_f1")),
                        "roc_auc": _clean_float(row.get("test_roc_auc")),
                        "pr_auc": _clean_float(row.get("test_pr_auc")),
                        "source": "iteration_log",
                    }.items()
                    if v is not None
                }
            else:
                metrics_by_id[spec.model_id] = {
                    k: v
                    for k, v in {
                        "n_clusters": int(row["n_clusters"]) if pd.notna(row.get("n_clusters")) else None,
                        "silhouette": _clean_float(row.get("silhouette")),
                        "davies_bouldin": _clean_float(row.get("davies_bouldin")),
                        "calinski_harabasz": _clean_float(row.get("calinski_harabasz")),
                        "min_cluster_share": _clean_float(row.get("min_cluster_share")),
                        "source": "iteration_log",
                    }.items()
                    if v is not None
                }

    # Merge clustering audit spreads when present in clustering_winner_audit.csv
    if task == "clustering":
        audit_path = get_tables_dir() / "clustering_winner_audit.csv"
        if audit_path.exists():
            audit_df = pd.read_csv(audit_path)
            prefix_map = {"kmeans": "KMeans", "gmm": "GMM", "emeans": "EMeans"}
            for model_id, prefix in prefix_map.items():
                sub = audit_df[audit_df["model"].astype(str).str.startswith(prefix)]
                if not sub.empty:
                    r = sub.iloc[0]
                    entry = metrics_by_id.setdefault(model_id, {})
                    for col in ("adr_spread_eur", "cancel_spread_pp", "mean_max_prob"):
                        val = _clean_float(r.get(col))
                        if val is not None:
                            entry[col] = val

    # Overlay freshly computed metrics from outputs/<task>/model_metrics.json
    json_path = get_outputs_dir(task) / "model_metrics.json"
    if json_path.exists():
        saved = json.loads(json_path.read_text(encoding="utf-8"))
        for model_id, payload in saved.items():
            if isinstance(payload, dict):
                merged = metrics_by_id.get(model_id, {})
                merged.update(payload)
                merged["source"] = "runtime"
                metrics_by_id[model_id] = merged

    return metrics_by_id


def get_model_metrics(task: str, model_id: str) -> dict[str, Any]:
    """Return evaluation metrics dictionary for a specific (task, model_id)."""
    return dict(load_task_metrics(task).get(model_id, {}))


__all__ = [
    "LEGACY_KEY_MAP",
    "MODEL_REGISTRY",
    "ModelSpec",
    "default_gui_selection",
    "get_artifact_path",
    "get_model_metrics",
    "get_model_spec",
    "get_models_for_task",
    "load_gui_selection",
    "load_task_metrics",
    "resolve_legacy_key",
    "save_gui_selection",
]
