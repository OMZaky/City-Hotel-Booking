from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from hotel_ml.config import get_outputs_dir
from hotel_ml.data.cleaning import APPROVED_INPUT_COLUMNS
from hotel_ml.registry import (
    MODEL_REGISTRY,
    get_artifact_path,
    get_champion,
    get_model,
    get_models,
)

MONTH_NAMES: tuple[str, ...] = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)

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


def build_booking_row(
    *,
    lead_time: int,
    arrival_date: str | dt.date | pd.Timestamp,
    stays_in_weekend_nights: int,
    stays_in_week_nights: int,
    adults: int,
    children: float = 0.0,
    babies: int = 0,
    meal: str = "BB",
    market_segment: str = "Online TA",
    distribution_channel: str = "TA/TO",
    reserved_room_type: str = "A",
    agent: str = "9",
    customer_type: str = "Transient",
    has_company: int = 0,
) -> pd.DataFrame:
    if adults < 1:
        raise ValueError("Adults must be >= 1 to match the study scope.")
    if (stays_in_weekend_nights + stays_in_week_nights) < 1:
        raise ValueError("Total reserved nights must be >= 1 to match the study scope.")
    if lead_time < 0:
        raise ValueError("LeadTime must be >= 0.")

    ts = pd.Timestamp(arrival_date)
    row = {
        "LeadTime": int(lead_time),
        "ArrivalDateYear": int(ts.year),
        "ArrivalDateMonth": MONTH_NAMES[ts.month - 1],
        "ArrivalDateWeekNumber": int(ts.isocalendar().week),
        "ArrivalDateDayOfMonth": int(ts.day),
        "ArrivalDate": ts,
        "StaysInWeekendNights": int(stays_in_weekend_nights),
        "StaysInWeekNights": int(stays_in_week_nights),
        "Adults": int(adults),
        "Children": float(children) if pd.notna(children) else float("nan"),
        "Babies": int(babies),
        "Meal": str(meal).strip(),
        "MarketSegment": str(market_segment).strip(),
        "DistributionChannel": str(distribution_channel).strip(),
        "ReservedRoomType": str(reserved_room_type).strip(),
        "Agent": str(agent).strip() or "no agent",
        "CustomerType": str(customer_type).strip(),
        "HasCompany": int(bool(has_company)),
    }
    return pd.DataFrame([row], columns=list(APPROVED_INPUT_COLUMNS))


def _file_status(path: Path) -> dict[str, Any]:
    if path.exists():
        stat = path.stat()
        return {
            "exists": True,
            "path": str(path),
            "size_mb": round(stat.st_size / (1024 * 1024), 2),
            "updated_at": dt.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"),
        }
    return {"exists": False, "path": str(path), "size_mb": 0.0, "updated_at": "missing"}


def artifact_status(task: str | None = None) -> list[dict[str, Any]]:
    tasks = [task] if task is not None else list(MODEL_REGISTRY.keys())
    rows: list[dict[str, Any]] = []
    for t in tasks:
        for spec in get_models(t):
            rows.append(
                {
                    "task": t,
                    "model_id": spec.model_id,
                    "display_name": spec.display_name,
                    "model_family": spec.model_family,
                    "is_champion": spec.is_champion,
                    **_file_status(get_artifact_path(spec)),
                }
            )
    return rows


def load_model(task: str, model_id: str | None = None) -> Any:
    spec = get_model(task, model_id) if model_id is not None else get_champion(task)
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
    chosen_id = model_id or get_champion("regression").model_id
    est = model if model is not None else load_model("regression", chosen_id)
    return max(0.0, float(est.predict(booking_df)[0]))


def predict_cancellation(
    booking_df: pd.DataFrame,
    *,
    threshold: float = 0.50,
    model_id: str | None = None,
    model: Any = None,
) -> dict[str, Any]:
    chosen_id = model_id or get_champion("classification").model_id
    est = model if model is not None else load_model("classification", chosen_id)
    prob = float(est.predict_proba(booking_df)[:, 1][0])
    pred = int(prob >= threshold)
    risk = "High Risk" if prob >= 0.65 else ("Medium Risk" if prob >= 0.40 else "Low Risk")
    return {
        "model_id": chosen_id,
        "probability": prob,
        "prediction": pred,
        "label": "Canceled" if pred == 1 else "Not Canceled",
        "threshold": float(threshold),
        "risk_band": risk,
    }


def _to_clustering_frame(booking_df: pd.DataFrame) -> pd.DataFrame:
    df = booking_df.copy()
    children = df["Children"].fillna(0) if "Children" in df.columns else 0
    babies = df["Babies"].fillna(0) if "Babies" in df.columns else 0
    df["HasKids"] = ((children + babies) > 0).astype(int)
    return df[CLUSTERING_COLUMNS]


def get_segment_label(model_id: str, cluster_id: int) -> str:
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
    model: Any = None,
) -> dict[str, Any]:
    chosen_id = model_id or get_champion("clustering").model_id
    est = model if model is not None else load_model("clustering", chosen_id)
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
        "cluster_id": cluster_id,
        "segment_name": get_segment_label(chosen_id, cluster_id),
    }
    if probs is not None:
        result["probabilities"] = probs
        result["confidence"] = max(probs)
    return result
