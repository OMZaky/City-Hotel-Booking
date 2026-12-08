"""Load saved models via the model registry and run single-booking inference."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from hotel_ml.config import get_outputs_dir
from hotel_ml.registry import (
    MODEL_REGISTRY,
    get_artifact_path,
    get_model_spec,
    get_models_for_task,
    load_gui_selection,
    resolve_legacy_key,
)

ARTIFACT_PATHS: dict[str, Path] = {
    "regression": get_artifact_path(get_model_spec("regression", "hybrid_ridge_xgb")),
    "classification_balanced": get_artifact_path(
        get_model_spec("classification", "xgboost_balanced")
    ),
    "classification_calibrated": get_artifact_path(
        get_model_spec("classification", "xgboost_calibrated")
    ),
    "clustering_kmeans": get_artifact_path(get_model_spec("clustering", "kmeans")),
    "clustering_gmm": get_artifact_path(get_model_spec("clustering", "gmm")),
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


def _file_status(path: Path) -> dict[str, Any]:
    if path.exists():
        stat = path.stat()
        return {
            "exists": True,
            "path": str(path),
            "size_mb": round(stat.st_size / (1024 * 1024), 2),
            "updated_at": dt.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
        }
    return {
        "exists": False,
        "path": str(path),
        "size_mb": 0.0,
        "updated_at": "missing",
    }


def all_artifact_status(task: str | None = None) -> list[dict[str, Any]]:
    """Return full status records for all registered models (optionally filtered by task)."""
    selection = load_gui_selection()
    tasks = [task] if task is not None else list(MODEL_REGISTRY.keys())
    rows: list[dict[str, Any]] = []
    for t in tasks:
        champ_id = selection["champions"][t]
        displayed_ids = set(selection["displayed_models"][t])
        for spec in get_models_for_task(t):
            info = _file_status(get_artifact_path(spec))
            rows.append(
                {
                    "task": t,
                    "model_id": spec.model_id,
                    "display_name": spec.display_name,
                    "model_family": spec.model_family,
                    "is_champion": spec.model_id == champ_id,
                    "is_displayed": spec.model_id in displayed_ids,
                    **info,
                }
            )
    return rows


def artifact_status(task: str | None = None, *, include_all: bool = False) -> dict[str, dict[str, Any]]:
    """Return existence, size, and update time for legacy keys or all registry models."""
    if include_all or task is not None:
        return {
            f"{row['task']}:{row['model_id']}": row for row in all_artifact_status(task=task)
        }
    return {key: _file_status(path) for key, path in ARTIFACT_PATHS.items()}


def load_model(key_or_id: str, *, task: str | None = None) -> Any:
    """Load a saved joblib artifact by (task, model_id) or legacy artifact key."""
    if task is not None:
        spec = get_model_spec(task, key_or_id)
    else:
        resolved_task, model_id = resolve_legacy_key(key_or_id)
        spec = get_model_spec(resolved_task, model_id)

    path = get_artifact_path(spec)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing model artifact '{path}'. Run `python run_pipeline.py --task {spec.task} --models {spec.model_id}`."
        )
    return joblib.load(path)


def predict_adr(
    booking_df: pd.DataFrame,
    *,
    model_id: str | None = None,
    model: Any = None,
) -> float:
    """Predict Average Daily Rate (EUR) using the requested or configured champion model."""
    chosen_id = model_id or load_gui_selection()["champions"]["regression"]
    est = model if model is not None else load_model(chosen_id, task="regression")
    pred = float(est.predict(booking_df)[0])
    return max(0.0, pred)


def predict_cancellation(
    booking_df: pd.DataFrame,
    *,
    threshold: float = 0.50,
    model_id: str | None = None,
    calibrated: bool | None = None,
    model: Any = None,
) -> dict[str, Any]:
    """Predict cancellation label, probability, and risk band for one booking."""
    if model_id is not None:
        chosen_id = model_id
    elif calibrated is not None:
        chosen_id = "xgboost_calibrated" if calibrated else "xgboost_balanced"
    else:
        chosen_id = load_gui_selection()["champions"]["classification"]

    est = model if model is not None else load_model(chosen_id, task="classification")
    prob = float(est.predict_proba(booking_df)[:, 1][0])
    pred = int(prob >= threshold)
    if prob >= 0.65:
        risk = "High Risk"
    elif prob >= 0.40:
        risk = "Medium Risk"
    else:
        risk = "Low Risk"
    return {
        "model_id": chosen_id,
        "probability": prob,
        "prediction": pred,
        "label": "Canceled" if pred == 1 else "Not Canceled",
        "threshold": float(threshold),
        "risk_band": risk,
        "mode": "calibrated" if chosen_id == "xgboost_calibrated" else chosen_id,
    }


def _to_clustering_frame(booking_df: pd.DataFrame) -> pd.DataFrame:
    df = booking_df.copy()
    children = df["Children"].fillna(0) if "Children" in df.columns else 0
    babies = df["Babies"].fillna(0) if "Babies" in df.columns else 0
    df["HasKids"] = ((children + babies) > 0).astype(int)
    return df[CLUSTERING_COLUMNS]


def get_segment_label(model_id: str, cluster_id: int) -> str:
    """Resolve human-readable cluster segment names from defaults or profile CSV."""
    if model_id == "kmeans" and cluster_id in KMEANS_SEGMENT_LABELS:
        return KMEANS_SEGMENT_LABELS[cluster_id]
    if model_id == "gmm" and cluster_id in GMM_SEGMENT_LABELS:
        return GMM_SEGMENT_LABELS[cluster_id]

    prof_path = get_outputs_dir("clustering") / f"{model_id}_profiles.csv"
    if prof_path.exists():
        prof = pd.read_csv(prof_path)
        sub = prof[prof["cluster"] == cluster_id]
        if not sub.empty:
            r = sub.iloc[0]
            seg = str(r.get("top_market_segment", "Booking"))
            lead = float(r.get("median_lead_time", 0.0))
            adults = float(r.get("mean_adults", 1.0))
            return f"{seg} (~{adults:.1f} adults, {lead:.0f}d median lead)"
    return f"Cluster {cluster_id}"


def predict_segment(
    booking_df: pd.DataFrame,
    *,
    model_id: str | None = None,
    method: str | None = None,
    model: Any = None,
) -> dict[str, Any]:
    """Assign a booking to its clustering segment using any registered clustering model."""
    chosen_id = model_id or method or load_gui_selection()["champions"]["clustering"]
    est = model if model is not None else load_model(chosen_id, task="clustering")
    x_seg = _to_clustering_frame(booking_df)

    if hasattr(est, "named_steps") and "pca" in est.named_steps and "model" in est.named_steps:
        x_pca = est.named_steps["pca"].transform(est.named_steps["prep"].transform(x_seg))
        model_step = est.named_steps["model"]
        cluster_id = int(model_step.predict(x_pca)[0])
        probs = (
            [float(p) for p in model_step.predict_proba(x_pca)[0]]
            if hasattr(model_step, "predict_proba")
            else None
        )
    else:
        cluster_id = int(est.predict(x_seg)[0])
        probs = (
            [float(p) for p in est.predict_proba(x_seg)[0]]
            if hasattr(est, "predict_proba")
            else None
        )

    result: dict[str, Any] = {
        "model_id": chosen_id,
        "method": chosen_id,
        "cluster_id": cluster_id,
        "segment_name": get_segment_label(chosen_id, cluster_id),
    }
    if probs is not None:
        result["probabilities"] = probs
        result["confidence"] = max(probs)
    return result
