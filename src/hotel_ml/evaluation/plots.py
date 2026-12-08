"""Seaborn-first visualization helpers for EDA, model evaluation, PCA/LDA, and clustering."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules and "google.colab" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def apply_seaborn_theme(style: str = "whitegrid", palette: str = "deep") -> None:
    """Apply consistent Seaborn styling across all generated project figures."""
    sns.set_theme(style=style, palette=palette, context="notebook")


def _save_and_close(fig: plt.Figure, save_path: Path | None, dpi: int = 150) -> Path | None:
    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_model_comparison(
    df: pd.DataFrame,
    *,
    x_col: str,
    y_col: str,
    hue_col: str = "stage",
    title: str,
    ylabel: str,
    save_path: Path | None = None,
) -> Path | None:
    """Seaborn grouped bar chart comparing baseline vs. tuned models."""
    apply_seaborn_theme()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=df, x=x_col, y=y_col, hue=hue_col, ax=ax)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=15)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    ax.legend(title="", frameon=True)
    return _save_and_close(fig, save_path)


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    title: str,
    save_path: Path | None = None,
    max_points: int = 4000,
    random_state: int = 42,
) -> Path | None:
    """Seaborn scatterplot of actual vs. predicted ADR with diagonal reference line."""
    apply_seaborn_theme()
    plot_df = pd.DataFrame({"Actual ADR": y_true, "Predicted ADR": y_pred})
    if len(plot_df) > max_points:
        plot_df = plot_df.sample(max_points, random_state=random_state)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.scatterplot(
        data=plot_df,
        x="Actual ADR",
        y="Predicted ADR",
        alpha=0.35,
        s=18,
        edgecolor=None,
        ax=ax,
    )
    lo = float(min(plot_df["Actual ADR"].min(), plot_df["Predicted ADR"].min()))
    hi = float(max(plot_df["Actual ADR"].max(), plot_df["Predicted ADR"].max()))
    ax.plot([lo, hi], [lo, hi], ls="--", color="crimson", lw=1.4, label="Ideal (y = x)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.legend(frameon=True)
    return _save_and_close(fig, save_path)


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    title: str,
    save_path: Path | None = None,
) -> Path | None:
    """Seaborn residual distribution and residuals-vs-predicted diagnostic panel."""
    apply_seaborn_theme()
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    diag = pd.DataFrame({"Predicted ADR": y_pred, "Residual": residuals})
    if len(diag) > 4000:
        diag_scatter = diag.sample(4000, random_state=42)
    else:
        diag_scatter = diag

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(data=diag, x="Residual", bins=50, kde=True, ax=axes[0])
    axes[0].axvline(0.0, ls="--", color="crimson", lw=1.2)
    axes[0].set_title(f"{title} — Residual Distribution", fontsize=11, fontweight="bold")

    sns.scatterplot(
        data=diag_scatter,
        x="Predicted ADR",
        y="Residual",
        alpha=0.3,
        s=16,
        edgecolor=None,
        ax=axes[1],
    )
    axes[1].axhline(0.0, ls="--", color="crimson", lw=1.2)
    axes[1].set_title(f"{title} — Residuals vs. Predicted", fontsize=11, fontweight="bold")
    return _save_and_close(fig, save_path)


def plot_confusion_matrix(
    cm: np.ndarray,
    *,
    title: str,
    save_path: Path | None = None,
) -> Path | None:
    """Seaborn annotated confusion matrix heatmap."""
    apply_seaborn_theme()
    labels = ["Not Canceled", "Canceled"]
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[f"Pred {l}" for l in labels],
        yticklabels=[f"Actual {l}" for l in labels],
        annot_kws={"size": 13},
        cbar=False,
        ax=ax,
    )
    ax.set_title(title, fontsize=12, fontweight="bold")
    return _save_and_close(fig, save_path)


def plot_roc_pr_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    title: str,
    save_path: Path | None = None,
) -> Path | None:
    """Seaborn side-by-side ROC and Precision-Recall curve comparison."""
    apply_seaborn_theme()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for name, (y_true, y_prob) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = roc_auc_score(y_true, y_prob)
        sns.lineplot(x=fpr, y=tpr, label=f"{name} (AUC={auc_val:.3f})", ax=axes[0], errorbar=None)

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ap_val = average_precision_score(y_true, y_prob)
        sns.lineplot(x=rec, y=prec, label=f"{name} (AP={ap_val:.3f})", ax=axes[1], errorbar=None)

    axes[0].plot([0, 1], [0, 1], ls="--", color="gray", lw=1.0)
    axes[0].set(title=f"{title} — ROC Curves", xlabel="False Positive Rate", ylabel="True Positive Rate")
    axes[1].set(title=f"{title} — Precision-Recall Curves", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend(frameon=True, fontsize=8)
    return _save_and_close(fig, save_path)


def plot_pca_variance(
    explained_variance_ratio: np.ndarray,
    *,
    thresholds: tuple[float, ...] = (0.90, 0.95),
    title: str = "PCA Explained Variance",
    save_path: Path | None = None,
) -> Path | None:
    """Seaborn scree & cumulative explained variance panel for PCA justification."""
    apply_seaborn_theme()
    n = len(explained_variance_ratio)
    comp = np.arange(1, n + 1)
    cum = np.cumsum(explained_variance_ratio)
    vdf = pd.DataFrame({"Component": comp, "Individual": explained_variance_ratio, "Cumulative": cum})

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    top_k = min(n, 25)
    sns.barplot(data=vdf.iloc[:top_k], x="Component", y="Individual", color="steelblue", ax=axes[0])
    axes[0].set(title=f"{title} — Top {top_k} Components", ylabel="Explained Variance Ratio")
    axes[0].tick_params(axis="x", labelsize=8)

    sns.lineplot(data=vdf, x="Component", y="Cumulative", marker="o", markersize=3, ax=axes[1])
    for thr, col in zip(thresholds, ["darkorange", "crimson"]):
        k_thr = int(np.argmax(cum >= thr) + 1)
        axes[1].axhline(thr, ls="--", color=col, lw=1.1, label=f"{int(thr*100)}% var (k={k_thr})")
        axes[1].axvline(k_thr, ls=":", color=col, lw=1.0)
    axes[1].set(title=f"{title} — Cumulative Variance", ylabel="Cumulative Explained Variance", ylim=(0, 1.03))
    axes[1].legend(frameon=True)
    return _save_and_close(fig, save_path)
