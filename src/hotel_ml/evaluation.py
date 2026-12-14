import json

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


def evaluate_regression(y_true, y_pred):
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mse": float(mean_squared_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_classification(y_true, y_pred, y_prob=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    if y_prob is not None:
        roc = float(roc_auc_score(y_true, y_prob))
        pr = float(average_precision_score(y_true, y_prob))
    else:
        roc = float("nan")
        pr = float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": roc,
        "pr_auc": pr,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_clustering(X_features, labels, silhouette_sample_size=10000, random_state=42):
    labels_arr = np.asarray(labels)
    valid = labels_arr != -1
    valid_labels = labels_arr[valid]
    n_clusters = len(np.unique(valid_labels))
    noise_share = float((~valid).mean())
    if n_clusters < 2 or len(valid_labels) <= n_clusters:
        return {
            "n_clusters": n_clusters,
            "noise_share": noise_share,
            "silhouette": float("nan"),
            "davies_bouldin": float("nan"),
            "calinski_harabasz": float("nan"),
        }

    X_valid = X_features[valid]
    if silhouette_sample_size:
        sample_n = min(silhouette_sample_size, len(X_valid))
    else:
        sample_n = None
    sil = silhouette_score(np.asarray(X_valid, dtype=np.float32), valid_labels, sample_size=sample_n, random_state=random_state)
    return {
        "n_clusters": n_clusters,
        "noise_share": noise_share,
        "silhouette": float(sil),
        "davies_bouldin": float(davies_bouldin_score(X_valid, valid_labels)),
        "calinski_harabasz": float(calinski_harabasz_score(X_valid, valid_labels)),
    }


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
