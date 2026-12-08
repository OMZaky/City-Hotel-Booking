"""Standardized evaluation metrics for Regression, Classification, and Clustering."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute required regression metrics: MAE, MSE, RMSE, and R2."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute required classification metrics including ROC-AUC, PR-AUC, and confusion matrix."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }
    if y_prob is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
    return metrics


def evaluate_clustering(
    X_features: np.ndarray,
    labels: np.ndarray,
    *,
    silhouette_sample_size: int | None = 10000,
    random_state: int = 42,
) -> dict[str, float | int]:
    """Compute strictly unsupervised internal clustering metrics.

    Handles noise label `-1` (if present, e.g., DBSCAN) by scoring non-noise points
    and reporting the noise ratio explicitly.
    """
    labels_arr = np.asarray(labels)
    valid_mask = labels_arr != -1
    noise_share = float((~valid_mask).mean())
    valid_labels = labels_arr[valid_mask]
    unique_clusters = np.unique(valid_labels)
    n_clusters = len(unique_clusters)

    if n_clusters < 2 or len(valid_labels) <= n_clusters:
        return {
            "n_clusters": n_clusters,
            "noise_share": noise_share,
            "silhouette": float("nan"),
            "davies_bouldin": float("nan"),
            "calinski_harabasz": float("nan"),
        }

    X_valid = X_features[valid_mask]
    X_sil = np.asarray(X_valid, dtype=np.float32)
    sample_n = (
        min(silhouette_sample_size, len(X_valid))
        if silhouette_sample_size is not None
        else None
    )
    try:
        sil = float(
            silhouette_score(
                X_sil,
                valid_labels,
                sample_size=sample_n,
                random_state=random_state,
            )
        )
    except MemoryError:
        sil = float(
            silhouette_score(
                X_sil,
                valid_labels,
                sample_size=min(5000, len(X_valid)),
                random_state=random_state,
            )
        )
    dbi = float(davies_bouldin_score(X_valid, valid_labels))
    chi = float(calinski_harabasz_score(X_valid, valid_labels))

    return {
        "n_clusters": n_clusters,
        "noise_share": noise_share,
        "silhouette": sil,
        "davies_bouldin": dbi,
        "calinski_harabasz": chi,
    }
