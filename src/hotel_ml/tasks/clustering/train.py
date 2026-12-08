"""Champion training pipeline for Task C: unsupervised guest segmentation."""

from __future__ import annotations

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
    get_artifacts_dir,
    get_figures_dir,
    get_outputs_dir,
    load_task_config,
)
from hotel_ml.data import load_cleaned_h2
from hotel_ml.evaluation import apply_seaborn_theme, evaluate_clustering, write_json
from hotel_ml.preprocessing import build_clustering_preprocessor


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


def _clustering_features(cfg: dict) -> tuple[list[str], list[str], list[str], list[str]]:
    num_cols = [c for c in cfg["features"]["numerical"] if c not in ("Children", "Babies")]
    log1p_cols = list(cfg["features"]["log1p_numerical"])
    bin_cols = [*cfg["features"]["binary"], "HasKids"]
    cat_cols = list(cfg["features"]["categorical"])
    return num_cols, log1p_cols, bin_cols, cat_cols


def train_clustering_champions() -> dict:
    """Fit K-Means (k=6), GMM (k=3), and Agglomerative dendrogram on booking features."""
    apply_seaborn_theme()
    cfg = load_task_config("clustering")
    df = load_cleaned_h2().reset_index(drop=True)
    df["HasKids"] = ((df["Children"].fillna(0) + df["Babies"]) > 0).astype(int)

    num_cols, log1p_cols, bin_cols, cat_cols = _clustering_features(cfg)
    x_cluster = df[num_cols + bin_cols + cat_cols].copy()
    posthoc = df[["ADR", "IsCanceled"]].copy()
    sil_sample = int(cfg["data"]["silhouette_sample_size"])

    km_prep = build_clustering_preprocessor(
        num_cols,
        cat_cols,
        binary_cols=bin_cols,
        log1p_cols=log1p_cols,
        use_log1p=False,
        scale_binary=False,
    )
    km_pipe = Pipeline(
        [
            ("prep", km_prep),
            ("pca", PCA(n_components=0.90, random_state=42)),
            ("model", KMeans(n_clusters=6, n_init=10, random_state=42)),
        ]
    )
    km_pipe.fit(x_cluster)
    x_km_prep = km_pipe.named_steps["prep"].transform(x_cluster)
    x_km_pca = km_pipe.named_steps["pca"].transform(x_km_prep)
    km_labels = km_pipe.named_steps["model"].predict(x_km_pca)
    km_metrics = evaluate_clustering(
        x_km_pca, km_labels, silhouette_sample_size=sil_sample, random_state=42
    )

    gmm_prep = build_clustering_preprocessor(
        num_cols,
        cat_cols,
        binary_cols=bin_cols,
        log1p_cols=log1p_cols,
        use_log1p=False,
        scale_binary=False,
    )
    gmm_pipe = Pipeline(
        [
            ("prep", gmm_prep),
            ("pca", PCA(n_components=0.90, random_state=42)),
            (
                "model",
                GaussianMixture(
                    n_components=3,
                    covariance_type="tied",
                    reg_covar=1e-4,
                    n_init=5,
                    max_iter=250,
                    random_state=42,
                ),
            ),
        ]
    )
    gmm_pipe.fit(x_cluster)
    x_gmm_pca = gmm_pipe.named_steps["pca"].transform(
        gmm_pipe.named_steps["prep"].transform(x_cluster)
    )
    gmm_labels = gmm_pipe.named_steps["model"].predict(x_gmm_pca)
    gmm_probs = gmm_pipe.named_steps["model"].predict_proba(x_gmm_pca)
    gmm_metrics = evaluate_clustering(
        x_gmm_pca, gmm_labels, silhouette_sample_size=sil_sample, random_state=42
    )

    art_dir = get_artifacts_dir("clustering")
    km_path = art_dir / "kmeans_champion_model.joblib"
    gmm_path = art_dir / "gmm_champion_model.joblib"
    joblib.dump(km_pipe, km_path)
    joblib.dump(gmm_pipe, gmm_path)

    out_dir = get_outputs_dir("clustering")
    km_prof = _summarize_clusters(x_cluster, posthoc, km_labels)
    gmm_prof = _summarize_clusters(x_cluster, posthoc, gmm_labels, gmm_probs)
    km_prof.to_csv(out_dir / "kmeans_profiles.csv", index=False)
    gmm_prof.to_csv(out_dir / "gmm_profiles.csv", index=False)

    # 2D PCA plot on a 10k sample for K-Means
    fig_dir = get_figures_dir()
    coords_2d = PCA(n_components=2, random_state=42).fit_transform(x_km_prep)
    rng = np.random.default_rng(42)
    vis_idx = rng.choice(len(x_cluster), size=min(10000, len(x_cluster)), replace=False)
    vis_df = pd.DataFrame(
        {
            "PC1": coords_2d[vis_idx, 0],
            "PC2": coords_2d[vis_idx, 1],
            "Cluster": km_labels[vis_idx].astype(str),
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

    # Truncated Ward dendrogram on the 5,000-row stratified sample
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
    x_agg_pca = PCA(n_components=0.90, random_state=42).fit_transform(agg_prep.fit_transform(x_sample))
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

    summary = {
        "kmeans": km_metrics,
        "gmm": gmm_metrics,
        "artifacts": {"kmeans": str(km_path), "gmm": str(gmm_path)},
    }
    write_json(out_dir / "champion_metrics.json", summary)
    return summary
