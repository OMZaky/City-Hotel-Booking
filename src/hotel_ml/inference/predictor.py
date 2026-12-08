"""Load saved champion models and run single-booking inference."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from hotel_ml.config import get_artifacts_dir

ARTIFACT_PATHS: dict[str, Path] = {
    "regression": get_artifacts_dir("regression") / "hybrid_ridge_xgb_model.joblib",
    "classification_balanced": get_artifacts_dir("classification") / "xgboost_champion_model.joblib",
    "classification_calibrated": get_artifacts_dir("classification") / "xgboost_calibrated_model.joblib",
    "clustering_kmeans": get_artifacts_dir("clustering") / "kmeans_champion_model.joblib",
    "clustering_gmm": get_artifacts_dir("clustering") / "gmm_champion_model.joblib",
}

CLUSTERING_COLUMNS: list[str] = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "HasCompany",
    "HasKids",
    "Meal",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "CustomerType",
]

KMEANS_SEGMENT_LABELS: dict[int, str] = {
    0: "Extended Stay & Family Vacations",
    1: "Core Leisure OTA Couples",
    2: "Premium 3-Adult Groups",
    3: "Ultra-Advance Groups (High Cancel Risk)",
    4: "Short-Notice Solo & Corporate",
    5: "Standard Mid-Advance Couples",
}

GMM_SEGMENT_LABELS: dict[int, str] = {
    0: "Short-Notice Solo & Corporate",
    1: "Core Leisure Couples & Families",
    2: "Ultra-Advance Groups (High Cancel Risk)",
}


def artifact_status() -> dict[str, dict[str, Any]]:
    """Return existence, size (MB), and modification timestamp for each artifact."""
    status: dict[str, dict[str, Any]] = {}
    for key, path in ARTIFACT_PATHS.items():
        if path.exists():
            stat = path.stat()
            status[key] = {
                "exists": True,
                "path": str(path),
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "updated_at": dt.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
            }
        else:
            status[key] = {
                "exists": False,
                "path": str(path),
                "size_mb": 0.0,
                "updated_at": "missing",
            }
    return status


def load_model(key: str) -> Any:
    """Load a saved joblib artifact or raise a clear error with the rebuild command."""
    if key not in ARTIFACT_PATHS:
        raise KeyError(f"Unknown artifact key: {key}")
    path = ARTIFACT_PATHS[key]
    if not path.exists():
        raise FileNotFoundError(
            f"Missing model artifact '{path}'. Run `python run_pipeline.py` to generate it."
        )
    return joblib.load(path)


def predict_adr(booking_df: pd.DataFrame, model: Any = None) -> float:
    """Predict Average Daily Rate (EUR) for a validated booking DataFrame."""
    est = model if model is not None else load_model("regression")
    pred = float(est.predict(booking_df)[0])
    return max(0.0, pred)


def predict_cancellation(
    booking_df: pd.DataFrame,
    *,
    threshold: float = 0.50,
    calibrated: bool = False,
    model: Any = None,
) -> dict[str, Any]:
    """Predict cancellation label, probability, and risk band for one booking."""
    key = "classification_calibrated" if calibrated else "classification_balanced"
    est = model if model is not None else load_model(key)
    prob = float(est.predict_proba(booking_df)[:, 1][0])
    pred = int(prob >= threshold)
    if prob >= 0.65:
        risk = "High Risk"
    elif prob >= 0.40:
        risk = "Medium Risk"
    else:
        risk = "Low Risk"
    return {
        "probability": prob,
        "prediction": pred,
        "label": "Canceled" if pred == 1 else "Not Canceled",
        "threshold": float(threshold),
        "risk_band": risk,
        "mode": "calibrated" if calibrated else "balanced",
    }


def _to_clustering_frame(booking_df: pd.DataFrame) -> pd.DataFrame:
    df = booking_df.copy()
    children = df["Children"].fillna(0) if "Children" in df.columns else 0
    babies = df["Babies"].fillna(0) if "Babies" in df.columns else 0
    df["HasKids"] = ((children + babies) > 0).astype(int)
    return df[CLUSTERING_COLUMNS]


def predict_segment(
    booking_df: pd.DataFrame,
    *,
    method: str = "kmeans",
    model: Any = None,
) -> dict[str, Any]:
    """Assign a booking to its K-Means (k=6) or GMM (k=3) segment."""
    X_seg = _to_clustering_frame(booking_df)
    if method == "gmm":
        est = model if model is not None else load_model("clustering_gmm")
        prep = est.named_steps["prep"]
        pca = est.named_steps["pca"]
        gmm = est.named_steps["model"]
        X_pca = pca.transform(prep.transform(X_seg))
        cluster_id = int(gmm.predict(X_pca)[0])
        probs = [float(p) for p in gmm.predict_proba(X_pca)[0]]
        return {
            "method": "gmm",
            "cluster_id": cluster_id,
            "segment_name": GMM_SEGMENT_LABELS.get(cluster_id, f"Cluster {cluster_id}"),
            "probabilities": probs,
            "confidence": max(probs),
        }

    est = model if model is not None else load_model("clustering_kmeans")
    cluster_id = int(est.predict(X_seg)[0])
    return {
        "method": "kmeans",
        "cluster_id": cluster_id,
        "segment_name": KMEANS_SEGMENT_LABELS.get(cluster_id, f"Cluster {cluster_id}"),
    }
