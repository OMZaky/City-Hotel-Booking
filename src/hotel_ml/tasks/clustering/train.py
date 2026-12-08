"""Training pipelines for all registered Task C (unsupervised clustering) models."""

from __future__ import annotations

import gc
import json
from collections.abc import Iterable
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline

from hotel_ml.config import (
    get_figures_dir,
    get_outputs_dir,
    load_task_config,
)
from hotel_ml.data import load_cleaned_h2
from hotel_ml.evaluation import apply_seaborn_theme, evaluate_clustering, write_json
from hotel_ml.preprocessing import build_clustering_preprocessor
from hotel_ml.registry import get_artifact_path, get_model_spec, get_models_for_task
from hotel_ml.tasks.clustering.emeans import EMeansClustering


def _summarize_clusters(
    x_raw: pd.DataFrame,
    posthoc: pd.DataFrame,
    labels: np.ndarray,
    probs: np.ndarray | None = None,
) -> pd.DataFrame:
    df = x_raw.copy()
    df["Cluster"] = labels
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["ADR"] = posthoc["ADR"].to_numpy()
    df["IsCanceled"] = posthoc["IsCanceled"].to_numpy()
    if probs is not None:
        df["MaxProb"] = probs.max(axis=1)

    rows = []
    for cl, sub in df.groupby("Cluster"):
        row: dict[str, Any] = {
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


def _clustering_features(cfg: dict) -> tuple[list[str], list[str], list[str], list[str]]:
    num_cols = [c for c in cfg["features"]["numerical"] if c not in ("Children", "Babies")]
    log1p_cols = list(cfg["features"]["log1p_numerical"])
    bin_cols = [*cfg["features"]["binary"], "HasKids"]
    cat_cols = list(cfg["features"]["categorical"])
    return num_cols, log1p_cols, bin_cols, cat_cols


def _build_clustering_pipeline(
    model_id: str,
    num_cols: list[str],
    cat_cols: list[str],
    bin_cols: list[str],
    log1p_cols: list[str],
) -> Pipeline:
    prep = build_clustering_preprocessor(
        num_cols,
        cat_cols,
        binary_cols=bin_cols,
        log1p_cols=log1p_cols,
        use_log1p=False,
        scale_binary=False,
    )
    if model_id == "kmeans":
        estimator: Any = KMeans(n_clusters=6, n_init=10, random_state=42)
    elif model_id == "gmm":
        estimator = GaussianMixture(
            n_components=3,
            covariance_type="tied",
            reg_covar=1e-4,
            n_init=5,
            max_iter=250,
            random_state=42,
        )
    elif model_id == "emeans":
        estimator = EMeansClustering(
            n_clusters=2,
            batch_size=1024,
            n_epochs=25,
            lr_max=0.15,
            lr_min=0.01,
            n_init=3,
            random_state=42,
        )
    else:
        raise KeyError(f"Unknown clustering model_id: {model_id}")

    return Pipeline([("prep", prep), ("pca", PCA(n_components=0.90, random_state=42)), ("model", estimator)])


def train_clustering_models(model_ids: Iterable[str] | None = None) -> dict[str, Any]:
    """Train selected unsupervised clustering pipelines and export artifacts, profiles, and metrics."""
    apply_seaborn_theme()
    selected = (
        list(model_ids)
        if model_ids is not None
        else [s.model_id for s in get_models_for_task("clustering")]
    )
    cfg = load_task_config("clustering")
    df = load_cleaned_h2().reset_index(drop=True)
    df["HasKids"] = ((df["Children"].fillna(0) + df["Babies"]) > 0).astype(int)

    num_cols, log1p_cols, bin_cols, cat_cols = _clustering_features(cfg)
    x_cluster = df[num_cols + bin_cols + cat_cols].copy()
    posthoc = df[["ADR", "IsCanceled"]].copy()
    sil_sample = int(cfg["data"]["silhouette_sample_size"])

    out_dir = get_outputs_dir("clustering")
    metrics_path = out_dir / "model_metrics.json"
    all_metrics: dict[str, Any] = (
        json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
    )
    trained_results: dict[str, Any] = {}
    fig_dir = get_figures_dir()

    for mid in selected:
        spec = get_model_spec("clustering", mid)
        pipe = _build_clustering_pipeline(mid, num_cols, cat_cols, bin_cols, log1p_cols)
        pipe.fit(x_cluster)
        x_prep = pipe.named_steps["prep"].transform(x_cluster)
        x_pca = pipe.named_steps["pca"].transform(x_prep)
        model_step = pipe.named_steps["model"]
        labels = model_step.predict(x_pca)
        probs = model_step.predict_proba(x_pca) if hasattr(model_step, "predict_proba") else None

        metrics = evaluate_clustering(
            x_pca, labels, silhouette_sample_size=sil_sample, random_state=42
        )
        prof = _summarize_clusters(x_cluster, posthoc, labels, probs)
        metrics["adr_spread_eur"] = round(
            float(prof["posthoc_mean_adr"].max() - prof["posthoc_mean_adr"].min()), 2
        )
        metrics["cancel_spread_pp"] = round(
            float((prof["posthoc_cancel_rate"].max() - prof["posthoc_cancel_rate"].min()) * 100.0), 2
        )

        art_path = get_artifact_path(spec)
        joblib.dump(pipe, art_path)
        del pipe, model_step, x_pca
        gc.collect()
        prof.to_csv(out_dir / f"{mid}_profiles.csv", index=False)

        all_metrics[mid] = metrics
        trained_results[mid] = {
            "model": spec.display_name,
            "metrics": metrics,
            "artifact": str(art_path),
        }

        if mid == "kmeans":
            coords_2d = PCA(n_components=2, random_state=42).fit_transform(x_prep)
            rng = np.random.default_rng(42)
            vis_idx = rng.choice(len(x_cluster), size=min(10000, len(x_cluster)), replace=False)
            vis_df = pd.DataFrame(
                {
                    "PC1": coords_2d[vis_idx, 0],
                    "PC2": coords_2d[vis_idx, 1],
                    "Cluster": labels[vis_idx].astype(str),
                }
            )
            fig, ax = plt.subplots(figsize=(8.5, 5.5))
            sns.scatterplot(
                data=vis_df, x="PC1", y="PC2", hue="Cluster", alpha=0.45, s=16, palette="tab10", ax=ax
            )
            ax.set(title="K-Means Booking Segments (k=6, 2D PCA projection)")
            fig.tight_layout()
            fig.savefig(fig_dir / "clust_kmeans_pca2d.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

    # Refresh Ward dendrogram whenever default champions are built
    if "kmeans" in selected or "gmm" in selected:
        seg_counts = df["MarketSegment"].value_counts()
        strata = df["MarketSegment"].where(
            ~df["MarketSegment"].isin(seg_counts[seg_counts < 10].index), "Other"
        )
        sample_n = int(cfg["data"]["agglomerative_sample_size"])
        sample_idx, _ = next(
            StratifiedShuffleSplit(n_splits=1, train_size=sample_n, random_state=42).split(df, strata)
        )
        x_sample = x_cluster.iloc[np.sort(sample_idx)]
        agg_prep = build_clustering_preprocessor(
            num_cols,
            cat_cols,
            binary_cols=bin_cols,
            log1p_cols=log1p_cols,
            use_log1p=True,
            scale_binary=False,
        )
        x_agg_pca = PCA(n_components=0.90, random_state=42).fit_transform(
            agg_prep.fit_transform(x_sample)
        )
        z_matrix = linkage(x_agg_pca, method="ward")
        fig, ax = plt.subplots(figsize=(11, 4.8))
        dendrogram(
            z_matrix,
            truncate_mode="lastp",
            p=30,
            show_leaf_counts=True,
            leaf_rotation=45,
            leaf_font_size=9,
            ax=ax,
        )
        ax.set(
            title="Agglomerative Ward Dendrogram (5,000 stratified rows)",
            xlabel="Merged clusters",
            ylabel="Linkage distance",
        )
        fig.tight_layout()
        fig.savefig(fig_dir / "clust_agg_dendrogram.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    write_json(metrics_path, all_metrics)
    if "kmeans" in trained_results and "gmm" in trained_results:
        write_json(
            out_dir / "champion_metrics.json",
            {
                "kmeans": trained_results["kmeans"]["metrics"],
                "gmm": trained_results["gmm"]["metrics"],
                "artifacts": {
                    "kmeans": trained_results["kmeans"]["artifact"],
                    "gmm": trained_results["gmm"]["artifact"],
                },
            },
        )
    return trained_results


def train_clustering_champions() -> dict[str, Any]:
    """Fit K-Means (k=6), GMM (k=3), and Agglomerative dendrogram on booking features."""
    res = train_clustering_models(("kmeans", "gmm"))
    return {
        "kmeans": res["kmeans"]["metrics"],
        "gmm": res["gmm"]["metrics"],
        "artifacts": {
            "kmeans": res["kmeans"]["artifact"],
            "gmm": res["gmm"]["artifact"],
        },
    }
