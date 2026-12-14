import datetime as dt

import joblib
import pandas as pd

from hotel_ml.data import APPROVED_INPUT_COLUMNS
from hotel_ml.registry import (
    MODEL_REGISTRY,
    get_artifact_path,
    get_champion,
    get_model,
    get_models,
)

CLUSTERING_COLUMNS = [
    "LeadTime", "StaysInWeekendNights", "StaysInWeekNights", "Adults",
    "HasCompany", "HasKids", "Meal", "MarketSegment",
    "DistributionChannel", "ReservedRoomType", "CustomerType",
]

KMEANS_SEGMENT_LABELS = {
    0: "Extended Stay & Family Vacations",
    1: "Core Leisure OTA Couples",
    2: "Premium 3-Adult Groups",
    3: "Ultra-Advance Groups (High Cancel Risk)",
    4: "Short-Notice Solo & Corporate",
    5: "Standard Mid-Advance Couples",
}

GMM_SEGMENT_LABELS = {
    0: "Short-Notice Solo & Corporate",
    1: "Core Leisure Couples & Families",
    2: "Ultra-Advance Groups (High Cancel Risk)",
}


def build_booking_row(
    lead_time,
    arrival_date,
    stays_in_weekend_nights,
    stays_in_week_nights,
    adults,
    children=0.0,
    babies=0,
    meal="BB",
    market_segment="Online TA",
    distribution_channel="TA/TO",
    reserved_room_type="A",
    agent="9",
    customer_type="Transient",
    has_company=0,
):
    if adults < 1 or (stays_in_weekend_nights + stays_in_week_nights) < 1 or lead_time < 0:
        raise ValueError("Need adults >= 1, total nights >= 1, and lead_time >= 0.")

    ts = pd.Timestamp(arrival_date)
    if pd.notna(children):
        children_val = float(children)
    else:
        children_val = float("nan")

    agent_clean = str(agent).strip()
    if not agent_clean:
        agent_clean = "no agent"

    row = {
        "LeadTime": int(lead_time),
        "ArrivalDateYear": int(ts.year),
        "ArrivalDateMonth": ts.month_name(),
        "ArrivalDateWeekNumber": int(ts.isocalendar().week),
        "ArrivalDateDayOfMonth": int(ts.day),
        "ArrivalDate": ts,
        "StaysInWeekendNights": int(stays_in_weekend_nights),
        "StaysInWeekNights": int(stays_in_week_nights),
        "Adults": int(adults),
        "Children": children_val,
        "Babies": int(babies),
        "Meal": str(meal).strip(),
        "MarketSegment": str(market_segment).strip(),
        "DistributionChannel": str(distribution_channel).strip(),
        "ReservedRoomType": str(reserved_room_type).strip(),
        "Agent": agent_clean,
        "CustomerType": str(customer_type).strip(),
        "HasCompany": int(bool(has_company)),
    }
    return pd.DataFrame([row], columns=list(APPROVED_INPUT_COLUMNS))


def artifact_status(task=None):
    if task:
        tasks = [task]
    else:
        tasks = list(MODEL_REGISTRY.keys())

    rows = []
    for t in tasks:
        for spec in get_models(t):
            path = get_artifact_path(spec)
            if path.exists():
                stat = path.stat()
                exists = True
                size_mb = round(stat.st_size / (1024 * 1024), 2)
                updated_at = dt.datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
            else:
                exists = False
                size_mb = 0.0
                updated_at = "missing"

            rows.append({
                "task": t,
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "model_family": spec.model_family,
                "is_champion": spec.is_champion,
                "exists": exists,
                "path": str(path),
                "size_mb": size_mb,
                "updated_at": updated_at,
            })
    return rows


def load_model(task, model_id=None):
    if model_id:
        spec = get_model(task, model_id)
    else:
        spec = get_champion(task)

    path = get_artifact_path(spec)
    if not path.exists():
        raise FileNotFoundError(f"Missing artifact '{path}'. Run `python run_pipeline.py --task {spec.task} --models {spec.model_id}`.")
    return joblib.load(path)


def predict_adr(booking_df, model_id=None, model=None):
    if model_id is None:
        chosen_id = get_champion("regression").model_id
    else:
        chosen_id = model_id

    if model is None:
        est = load_model("regression", chosen_id)
    else:
        est = model
    return max(0.0, float(est.predict(booking_df)[0]))


def predict_cancellation(booking_df, threshold=0.50, model_id=None, model=None):
    if model_id is None:
        chosen_id = get_champion("classification").model_id
    else:
        chosen_id = model_id

    if model is None:
        est = load_model("classification", chosen_id)
    else:
        est = model

    prob = float(est.predict_proba(booking_df)[:, 1][0])
    pred = int(prob >= threshold)
    if pred == 1:
        label = "Canceled"
    else:
        label = "Not Canceled"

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
        "label": label,
        "threshold": float(threshold),
        "risk_band": risk,
    }


def get_segment_label(model_id, cluster_id):
    if model_id == "kmeans" and cluster_id in KMEANS_SEGMENT_LABELS:
        return KMEANS_SEGMENT_LABELS[cluster_id]
    if model_id == "gmm" and cluster_id in GMM_SEGMENT_LABELS:
        return GMM_SEGMENT_LABELS[cluster_id]
    return f"Cluster {cluster_id}"


def predict_segment(booking_df, model_id=None, model=None):
    if model_id is None:
        chosen_id = get_champion("clustering").model_id
    else:
        chosen_id = model_id

    if model is None:
        est = load_model("clustering", chosen_id)
    else:
        est = model

    x_seg = booking_df.copy()
    has_kids = (x_seg["Children"].fillna(0) + x_seg["Babies"].fillna(0)) > 0
    x_seg["HasKids"] = has_kids.astype(int)
    x_seg = x_seg[CLUSTERING_COLUMNS]

    x_pca = est.named_steps["pca"].transform(est.named_steps["prep"].transform(x_seg))
    model_step = est.named_steps["model"]
    cluster_id = int(model_step.predict(x_pca)[0])

    result = {
        "model_id": chosen_id,
        "cluster_id": cluster_id,
        "segment_name": get_segment_label(chosen_id, cluster_id),
    }
    if hasattr(model_step, "predict_proba"):
        probs = []
        for p in model_step.predict_proba(x_pca)[0]:
            probs.append(float(p))
        result["probabilities"] = probs
        result["confidence"] = max(probs)
    return result
