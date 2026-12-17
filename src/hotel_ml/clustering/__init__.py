import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hotel_ml.config import get_outputs_dir
from hotel_ml.evaluation import evaluate_clustering, write_json
from hotel_ml.registry import get_artifact_path, get_model, get_models

RANDOM_STATE = 42
FEATURES = ["LeadTime", "Adults", "Children"]
SILHOUETTE_SAMPLE = 10_000

# src/hotel_ml/clustering/__init__.py -> parents[3] is the project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data" / "processed"


# ---------- data + preprocessing ----------
def load_final_train():
    return pd.read_csv(DATA_DIR / "final_train.csv")


def build_preprocess():
    return ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), FEATURES),
    ])


def make_pipeline(model):
    return Pipeline([("prep", build_preprocess()), ("model", model)])


# ---------- describe each cluster ----------
def profile(df, labels, probs=None):
    df = df.copy()
    df["cluster"] = labels
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    if probs is not None:
        df["MaxProb"] = probs.max(axis=1)

    rows = []
    for c, sub in df.groupby("cluster"):
        row = {
            "cluster": int(c),
            "rows": len(sub),
            "share": round(len(sub) / len(df), 4),
            "median_lead_time": round(float(sub["LeadTime"].median()), 1),
            "median_nights": round(float(sub["TotalNights"].median()), 1),
            "mean_adults": round(float(sub["Adults"].mean()), 2),
            "mean_children": round(float(sub["Children"].mean()), 2),
            "top_market_segment": str(sub["MarketSegment"].mode().iloc[0]),
            "top_customer_type": str(sub["CustomerType"].mode().iloc[0]),
            "top_meal": str(sub["Meal"].mode().iloc[0]),
            # post-hoc: NOT used for clustering, only to describe the segments
            "posthoc_mean_adr": round(float(sub["ADR"].mean()), 2),
            "posthoc_median_adr": round(float(sub["ADR"].median()), 2),
            "posthoc_cancel_rate": round(float(sub["IsCanceled"].mean()), 4),
        }
        if probs is not None:
            row["mean_max_prob"] = round(float(sub["MaxProb"].mean()), 4)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------- save ----------
def save_metrics(key, metrics):
    path = get_outputs_dir("clustering") / "model_metrics.json"
    all_metrics = {}
    if path.exists():
        with open(path) as f:
            all_metrics = json.load(f)
    all_metrics[key] = metrics
    write_json(path, all_metrics)


def train_and_save(model_id, model, df=None):
    if df is None:
        df = load_final_train()
    X = df[FEATURES]

    pipe = make_pipeline(model).fit(X)
    labels = pipe.predict(X)
    probs = pipe.predict_proba(X) if hasattr(model, "predict_proba") else None

    X_scaled = pipe.named_steps["prep"].transform(X)
    metrics = evaluate_clustering(X_scaled, labels,
                                  silhouette_sample_size=SILHOUETTE_SAMPLE,
                                  random_state=RANDOM_STATE)
    prof = profile(df, labels, probs)
    metrics["adr_spread_eur"] = round(float(prof["posthoc_mean_adr"].max() - prof["posthoc_mean_adr"].min()), 2)
    metrics["cancel_spread_pp"] = round(float((prof["posthoc_cancel_rate"].max() - prof["posthoc_cancel_rate"].min()) * 100), 2)
    metrics["cancel_spread_pp"] = round(float((prof["posthoc_cancel_rate"].max() - prof["posthoc_cancel_rate"].min()) * 100), 2)
    if probs is not None:
        metrics["mean_max_prob"] = round(float(probs.max(axis=1).mean()), 4)

    joblib.dump(pipe, get_artifact_path(get_model("clustering", model_id)))
    joblib.dump(pipe, get_artifact_path(get_model("clustering", model_id)))
    prof.to_csv(get_outputs_dir("clustering") / f"{model_id}_profiles.csv", index=False)
    save_metrics(model_id, metrics)
    return pipe, metrics


def train_clustering_models(model_ids=None):
    from . import agglomerative, gmm, kmeans   # imported here to avoid a circular import

    builders = {"kmeans": kmeans.build, "gmm": gmm.build}
    if model_ids is None:
        model_ids = [s.model_id for s in get_models("clustering")]

    df = load_final_train()
    results = {}
    for mid in model_ids:
        spec = get_model("clustering", mid)
        pipe, metrics = train_and_save(mid, builders[mid](), df)
        results[mid] = {"model": spec.display_name, "metrics": metrics,
                        "artifact": str(get_artifact_path(spec))}

    if model_ids:
        save_metrics("agglomerative", agglomerative.run(df))
    return results