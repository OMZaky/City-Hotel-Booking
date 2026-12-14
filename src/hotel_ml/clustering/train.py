import json

import joblib
import pandas as pd

from hotel_ml.clustering.agglomerative import run_agglomerative
from hotel_ml.clustering.gmm import build_gmm
from hotel_ml.clustering.kmeans import build_kmeans
from hotel_ml.config import get_outputs_dir, load_task_config
from hotel_ml.data import load_cleaned_h2
from hotel_ml.evaluation import evaluate_clustering, write_json
from hotel_ml.preprocessing import build_clustering_preprocessor
from hotel_ml.registry import get_artifact_path, get_model, get_models


def _summarize_clusters(x_raw, posthoc, labels, probs=None):
    df = x_raw.copy()
    df["Cluster"] = labels
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["ADR"] = posthoc["ADR"].to_numpy()
    df["IsCanceled"] = posthoc["IsCanceled"].to_numpy()
    if probs is not None:
        df["MaxProb"] = probs.max(axis=1)

    rows = []
    for cl, sub in df.groupby("Cluster"):
        row = {
            "cluster": int(cl),
            "rows": len(sub),
            "share": round(len(sub) / len(df), 4),
            "median_lead_time": round(float(sub["LeadTime"].median()), 1),
            "median_nights": round(float(sub["TotalNights"].median()), 1),
            "mean_adults": round(float(sub["Adults"].mean()), 2),
            "has_company_rate": round(float(sub["HasCompany"].mean()), 4),
            "has_kids_rate": round(float(sub["HasKids"].mean()), 4),
            "top_market_segment": str(sub["MarketSegment"].mode().iloc[0]),
            "top_customer_type": str(sub["CustomerType"].mode().iloc[0]),
            "top_meal": str(sub["Meal"].mode().iloc[0]),
            "posthoc_mean_adr": round(float(sub["ADR"].mean()), 2),
            "posthoc_median_adr": round(float(sub["ADR"].median()), 2),
            "posthoc_cancel_rate": round(float(sub["IsCanceled"].mean()), 4),
        }
        if probs is not None:
            row["mean_max_prob"] = round(float(sub["MaxProb"].mean()), 4)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("cluster").reset_index(drop=True)


def train_clustering_models(model_ids=None):
    if model_ids is not None:
        selected = list(model_ids)
    else:
        selected = []
        for s in get_models("clustering"):
            selected.append(s.model_id)

    cfg = load_task_config("clustering")
    df = load_cleaned_h2().reset_index(drop=True)
    df["HasKids"] = ((df["Children"].fillna(0) + df["Babies"]) > 0).astype(int)

    num_cols = []
    for c in cfg["features"]["numerical"]:
        if c not in ("Children", "Babies"):
            num_cols.append(c)
    log1p_cols = list(cfg["features"]["log1p_numerical"])
    bin_cols = list(cfg["features"]["binary"]) + ["HasKids"]
    cat_cols = list(cfg["features"]["categorical"])

    x_cluster = df[num_cols + bin_cols + cat_cols].copy()
    posthoc = df[["ADR", "IsCanceled"]].copy()
    sil_sample = int(cfg["data"]["silhouette_sample_size"])
    builders = {"kmeans": build_kmeans, "gmm": build_gmm}

    out_dir = get_outputs_dir("clustering")
    metrics_path = out_dir / "model_metrics.json"
    all_metrics = {}
    if metrics_path.exists():
        with open(metrics_path) as f:
            all_metrics = json.load(f)

    results = {}
    for mid in selected:
        spec = get_model("clustering", mid)
        prep = build_clustering_preprocessor(num_cols, cat_cols, binary_cols=bin_cols, log1p_cols=log1p_cols, use_log1p=False)
        pipe = builders[mid](prep).fit(x_cluster)

        x_pca = pipe.named_steps["pca"].transform(pipe.named_steps["prep"].transform(x_cluster))
        model_step = pipe.named_steps["model"]
        labels = model_step.predict(x_pca)
        if hasattr(model_step, "predict_proba"):
            probs = model_step.predict_proba(x_pca)
        else:
            probs = None

        metrics = evaluate_clustering(x_pca, labels, silhouette_sample_size=sil_sample, random_state=42)
        prof = _summarize_clusters(x_cluster, posthoc, labels, probs)
        metrics["adr_spread_eur"] = round(float(prof["posthoc_mean_adr"].max() - prof["posthoc_mean_adr"].min()), 2)
        metrics["cancel_spread_pp"] = round(float((prof["posthoc_cancel_rate"].max() - prof["posthoc_cancel_rate"].min()) * 100.0), 2)

        art_path = get_artifact_path(spec)
        joblib.dump(pipe, art_path)
        prof.to_csv(out_dir / f"{mid}_profiles.csv", index=False)

        all_metrics[mid] = metrics
        results[mid] = {"model": spec.display_name, "metrics": metrics, "artifact": str(art_path)}

    if selected:
        sample_n = int(cfg["data"]["agglomerative_sample_size"])
        all_metrics["agglomerative"] = run_agglomerative(df, x_cluster, num_cols, cat_cols, bin_cols, log1p_cols, sample_n=sample_n)

    write_json(metrics_path, all_metrics)
    return results
