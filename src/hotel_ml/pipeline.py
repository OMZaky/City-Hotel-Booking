"""Simple end-to-end training pipeline for the selected champion models."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import confusion_matrix
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor

from hotel_ml.config import (
    get_artifacts_dir,
    get_figures_dir,
    get_outputs_dir,
    load_task_config,
    resolve_path,
)
from hotel_ml.data import (
    load_cleaned_h2,
    load_task_datasets,
    regenerate_processed_datasets,
)
from hotel_ml.evaluation import (
    apply_seaborn_theme,
    evaluate_classification,
    evaluate_clustering,
    evaluate_regression,
    plot_actual_vs_predicted,
    plot_confusion_matrix,
    plot_residuals,
    plot_roc_pr_curves,
)
from hotel_ml.preprocessing import (
    ResidualHybridRegressor,
    apply_training_target_cap,
    build_clustering_preprocessor,
    build_supervised_preprocessor,
)


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def train_regression_champion() -> dict:
    """Fit Hybrid Ridge + XGBoost regressor on final_train and evaluate on test."""
    ds = load_task_datasets("regression")
    X_ft, y_ft, _ = apply_training_target_cap(
        ds.X_final_train, ds.y_final_train, upper_cap=1000.0, mode="drop"
    )
    y_te = ds.y_test.to_numpy()

    lin_stage = Pipeline(
        steps=[
            (
                "prep",
                build_supervised_preprocessor(
                    include_arrival_year=True,
                    include_arrival_month=True,
                    add_cyclical_calendar=True,
                    add_stay_guest_ratios=True,
                    scale_numeric=True,
                    sparse_output=False,
                    min_agent_frequency=50,
                    min_low_card_frequency=5,
                    drop_collinear_totals=False,
                ),
            ),
            ("model", Ridge(alpha=200.0)),
        ]
    )
    res_stage = Pipeline(
        steps=[
            (
                "prep",
                build_supervised_preprocessor(
                    include_arrival_year=False,
                    include_arrival_month=False,
                    add_cyclical_calendar=False,
                    add_stay_guest_ratios=False,
                    scale_numeric=False,
                    sparse_output=False,
                    min_agent_frequency=100,
                    min_low_card_frequency=5,
                    drop_collinear_totals=False,
                ),
            ),
            (
                "model",
                XGBRegressor(
                    n_estimators=600,
                    learning_rate=0.04,
                    max_depth=5,
                    min_child_weight=25,
                    subsample=0.7,
                    colsample_bytree=0.9,
                    reg_lambda=5.0,
                    tree_method="hist",
                    device="cpu",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    model = ResidualHybridRegressor(
        linear_estimator=lin_stage,
        residual_estimator=res_stage,
        min_value=0.0,
    )
    model.fit(X_ft, y_ft)
    preds = model.predict(ds.X_test)
    metrics = evaluate_regression(y_te, preds)

    art_path = get_artifacts_dir("regression") / "hybrid_ridge_xgb_model.joblib"
    joblib.dump(model, art_path)

    fig_dir = get_figures_dir()
    plot_actual_vs_predicted(
        y_te,
        preds,
        title="Hybrid Ridge + XGBoost Test Actual vs Predicted ADR",
        save_path=fig_dir / "reg_hybrid_actual_vs_pred.png",
    )
    plot_residuals(
        y_te,
        preds,
        title="Hybrid Ridge + XGBoost Test Diagnostics",
        save_path=fig_dir / "reg_hybrid_residuals.png",
    )

    out_path = get_outputs_dir("regression") / "champion_metrics.json"
    summary = {"model": "Hybrid Ridge + XGBoost", "metrics": metrics, "artifact": str(art_path)}
    _write_json(out_path, summary)
    return summary


def _build_xgb_clf_pipeline(scale_pos_weight: float) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "prep",
                build_supervised_preprocessor(
                    include_arrival_year=False,
                    include_arrival_month=True,
                    add_cyclical_calendar=False,
                    add_stay_guest_ratios=False,
                    scale_numeric=False,
                    sparse_output=False,
                    min_agent_frequency=20,
                    min_low_card_frequency=5,
                    drop_collinear_totals=False,
                ),
            ),
            (
                "model",
                XGBClassifier(
                    n_estimators=1200,
                    learning_rate=0.008,
                    max_depth=5,
                    min_child_weight=8,
                    subsample=0.75,
                    colsample_bytree=0.75,
                    reg_alpha=0.1,
                    reg_lambda=8.0,
                    gamma=0.1,
                    scale_pos_weight=scale_pos_weight,
                    tree_method="hist",
                    device="cpu",
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def train_classification_champion() -> dict:
    """Fit balanced and calibrated XGBoost classifiers on final_train and evaluate on test."""
    ds = load_task_datasets("classification")
    y_ft = ds.y_final_train.astype(int).to_numpy()
    y_te = ds.y_test.astype(int).to_numpy()
    spw = float((y_ft == 0).sum() / (y_ft == 1).sum())

    bal_model = _build_xgb_clf_pipeline(spw)
    cal_model = _build_xgb_clf_pipeline(1.0)
    bal_model.fit(ds.X_final_train, y_ft)
    cal_model.fit(ds.X_final_train, y_ft)

    prob_bal = bal_model.predict_proba(ds.X_test)[:, 1]
    pred_bal = (prob_bal >= 0.50).astype(int)
    metrics_bal = evaluate_classification(y_te, pred_bal, prob_bal)

    prob_cal = cal_model.predict_proba(ds.X_test)[:, 1]
    pred_cal = (prob_cal >= 0.50).astype(int)
    metrics_cal = evaluate_classification(y_te, pred_cal, prob_cal)

    art_dir = get_artifacts_dir("classification")
    bal_path = art_dir / "xgboost_champion_model.joblib"
    cal_path = art_dir / "xgboost_calibrated_model.joblib"
    joblib.dump(bal_model, bal_path)
    joblib.dump(cal_model, cal_path)

    fig_dir = get_figures_dir()
    plot_confusion_matrix(
        confusion_matrix(y_te, pred_bal),
        title="XGBoost Balanced Test Confusion Matrix (t=0.50)",
        save_path=fig_dir / "clf_xgb_confusion_matrix.png",
    )
    plot_roc_pr_curves(
        {
            f"XGBoost Balanced (spw={spw:.2f})": (y_te, prob_bal),
            "XGBoost Calibrated (spw=1.0)": (y_te, prob_cal),
        },
        title="Classification XGBoost Champions",
        save_path=fig_dir / "clf_xgb_roc_pr.png",
    )

    out_path = get_outputs_dir("classification") / "champion_metrics.json"
    summary = {
        "balanced_metrics": metrics_bal,
        "calibrated_metrics": metrics_cal,
        "scale_pos_weight": round(spw, 4),
        "artifacts": {"balanced": str(bal_path), "calibrated": str(cal_path)},
    }
    _write_json(out_path, summary)
    return summary


def _summarize_clusters(
    X_raw: pd.DataFrame,
    posthoc: pd.DataFrame,
    labels: np.ndarray,
    probs: np.ndarray | None = None,
) -> pd.DataFrame:
    df = X_raw.copy()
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
    bin_cols = list(cfg["features"]["binary"]) + ["HasKids"]
    cat_cols = list(cfg["features"]["categorical"])
    return num_cols, log1p_cols, bin_cols, cat_cols


def train_clustering_champions() -> dict:
    """Fit K-Means (k=6), GMM (k=3), and Agglomerative dendrogram on booking features."""
    apply_seaborn_theme()
    cfg = load_task_config("clustering")
    df = load_cleaned_h2().reset_index(drop=True)
    df["HasKids"] = ((df["Children"].fillna(0) + df["Babies"]) > 0).astype(int)

    num_cols, log1p_cols, bin_cols, cat_cols = _clustering_features(cfg)
    X_cluster = df[num_cols + bin_cols + cat_cols].copy()
    posthoc = df[["ADR", "IsCanceled"]].copy()
    sil_sample = int(cfg["data"]["silhouette_sample_size"])

    km_prep = build_clustering_preprocessor(
        num_cols, cat_cols, binary_cols=bin_cols, log1p_cols=log1p_cols, use_log1p=False, scale_binary=False
    )
    km_pipe = Pipeline([
        ("prep", km_prep),
        ("pca", PCA(n_components=0.90, random_state=42)),
        ("model", KMeans(n_clusters=6, n_init=10, random_state=42)),
    ])
    km_pipe.fit(X_cluster)
    X_km_prep = km_pipe.named_steps["prep"].transform(X_cluster)
    X_km_pca = km_pipe.named_steps["pca"].transform(X_km_prep)
    km_labels = km_pipe.named_steps["model"].predict(X_km_pca)
    km_metrics = evaluate_clustering(X_km_pca, km_labels, silhouette_sample_size=sil_sample, random_state=42)

    gmm_prep = build_clustering_preprocessor(
        num_cols, cat_cols, binary_cols=bin_cols, log1p_cols=log1p_cols, use_log1p=False, scale_binary=False
    )
    gmm_pipe = Pipeline([
        ("prep", gmm_prep),
        ("pca", PCA(n_components=0.90, random_state=42)),
        ("model", GaussianMixture(n_components=3, covariance_type="tied", reg_covar=1e-4, n_init=5, max_iter=250, random_state=42)),
    ])
    gmm_pipe.fit(X_cluster)
    X_gmm_pca = gmm_pipe.named_steps["pca"].transform(gmm_pipe.named_steps["prep"].transform(X_cluster))
    gmm_labels = gmm_pipe.named_steps["model"].predict(X_gmm_pca)
    gmm_probs = gmm_pipe.named_steps["model"].predict_proba(X_gmm_pca)
    gmm_metrics = evaluate_clustering(X_gmm_pca, gmm_labels, silhouette_sample_size=sil_sample, random_state=42)

    art_dir = get_artifacts_dir("clustering")
    km_path = art_dir / "kmeans_champion_model.joblib"
    gmm_path = art_dir / "gmm_champion_model.joblib"
    joblib.dump(km_pipe, km_path)
    joblib.dump(gmm_pipe, gmm_path)

    out_dir = get_outputs_dir("clustering")
    km_prof = _summarize_clusters(X_cluster, posthoc, km_labels)
    gmm_prof = _summarize_clusters(X_cluster, posthoc, gmm_labels, gmm_probs)
    km_prof.to_csv(out_dir / "kmeans_profiles.csv", index=False)
    gmm_prof.to_csv(out_dir / "gmm_profiles.csv", index=False)

    # 2D PCA plot on a 10k sample for K-Means
    fig_dir = get_figures_dir()
    coords_2d = PCA(n_components=2, random_state=42).fit_transform(X_km_prep)
    rng = np.random.default_rng(42)
    vis_idx = rng.choice(len(X_cluster), size=min(10000, len(X_cluster)), replace=False)
    vis_df = pd.DataFrame({
        "PC1": coords_2d[vis_idx, 0],
        "PC2": coords_2d[vis_idx, 1],
        "Cluster": km_labels[vis_idx].astype(str),
    })
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    sns.scatterplot(data=vis_df, x="PC1", y="PC2", hue="Cluster", alpha=0.45, s=16, palette="tab10", ax=ax)
    ax.set(title="K-Means Booking Segments (k=6, 2D PCA projection)")
    fig.tight_layout()
    fig.savefig(fig_dir / "clust_kmeans_pca2d.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Truncated Ward dendrogram on the 5,000-row stratified sample
    seg_counts = df["MarketSegment"].value_counts()
    strata = df["MarketSegment"].where(~df["MarketSegment"].isin(seg_counts[seg_counts < 10].index), "Other")
    sample_n = int(cfg["data"]["agglomerative_sample_size"])
    sample_idx, _ = next(StratifiedShuffleSplit(n_splits=1, train_size=sample_n, random_state=42).split(df, strata))
    X_sample = X_cluster.iloc[np.sort(sample_idx)]
    agg_prep = build_clustering_preprocessor(
        num_cols, cat_cols, binary_cols=bin_cols, log1p_cols=log1p_cols, use_log1p=True, scale_binary=False
    )
    X_agg_pca = PCA(n_components=0.90, random_state=42).fit_transform(agg_prep.fit_transform(X_sample))
    Z = linkage(X_agg_pca, method="ward")
    fig, ax = plt.subplots(figsize=(11, 4.8))
    dendrogram(Z, truncate_mode="lastp", p=30, show_leaf_counts=True, leaf_rotation=45, leaf_font_size=9, ax=ax)
    ax.set(title="Agglomerative Ward Dendrogram (5,000 stratified rows)", xlabel="Merged clusters", ylabel="Linkage distance")
    fig.tight_layout()
    fig.savefig(fig_dir / "clust_agg_dendrogram.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "kmeans": km_metrics,
        "gmm": gmm_metrics,
        "artifacts": {"kmeans": str(km_path), "gmm": str(gmm_path)},
    }
    _write_json(out_dir / "champion_metrics.json", summary)
    return summary


def run_all(
    tasks: Iterable[str] = ("regression", "classification", "clustering"),
    *,
    regenerate_data: bool = False,
) -> dict:
    """Run requested task pipelines sequentially and return collected metrics."""
    processed_h2 = resolve_path("data/processed/H2.csv")
    if regenerate_data or not processed_h2.exists():
        regenerate_processed_datasets(write_csvs=True)

    results: dict[str, dict] = {}
    task_set = list(tasks)
    if "regression" in task_set:
        results["regression"] = train_regression_champion()
    if "classification" in task_set:
        results["classification"] = train_classification_champion()
    if "clustering" in task_set:
        results["clustering"] = train_clustering_champions()
    return results
