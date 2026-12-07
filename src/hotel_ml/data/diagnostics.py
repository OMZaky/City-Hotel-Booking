"""Training-only EDA, split-drift diagnostics, and data-quality reporting for H2."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import matplotlib
if "ipykernel" not in sys.modules and "google.colab" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from hotel_ml.config import get_figures_dir
from hotel_ml.data.loader import load_supervised_splits, regenerate_processed_datasets
from hotel_ml.data.splits import verify_split_integrity
from hotel_ml.evaluation.plots import apply_seaborn_theme
from hotel_ml.evaluation.reporting import save_comparison_table, save_json_report


def compute_split_diagnostics(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Summarize size, date ranges, LeadTime censoring, targets, and unseen Agents per split."""
    train_agents = set(splits["train"]["Agent"].astype(str).unique())
    ft_agents = set(splits["final_train"]["Agent"].astype(str).unique())

    rows: list[dict[str, Any]] = []
    for name in ("train", "validation", "final_train", "test"):
        d = splits[name]
        ad = pd.to_datetime(d["ArrivalDate"])
        bd = ad - pd.to_timedelta(d["LeadTime"], unit="D")
        agents = set(d["Agent"].astype(str).unique())
        if name == "validation":
            unseen_agents = len(agents - train_agents)
        elif name == "test":
            unseen_agents = len(agents - ft_agents)
        else:
            unseen_agents = 0

        rows.append(
            {
                "split": name,
                "rows": len(d),
                "booking_start": str(bd.min().date()),
                "booking_end": str(bd.max().date()),
                "arrival_start": str(ad.min().date()),
                "arrival_end": str(ad.max().date()),
                "lead_time_median": float(d["LeadTime"].median()),
                "lead_time_max": int(d["LeadTime"].max()),
                "cancel_rate": float(d["IsCanceled"].mean()),
                "adr_mean": float(d["ADR"].mean()),
                "adr_median": float(d["ADR"].median()),
                "adr_max": float(d["ADR"].max()),
                "zero_adr_rows": int((d["ADR"] == 0).sum()),
                "adr_over_500_rows": int((d["ADR"] > 500).sum()),
                "missing_children_rows": int(d["Children"].isna().sum()),
                "unique_agents": len(agents),
                "unseen_agents_vs_prior_train": unseen_agents,
            }
        )
    return pd.DataFrame(rows)


def generate_eda_and_split_figures(
    splits: dict[str, pd.DataFrame],
) -> dict[str, Path]:
    """Generate training-only Seaborn EDA figures plus chronological split-drift panel."""
    apply_seaborn_theme()
    fig_dir = get_figures_dir()
    train_df = splits["train"].copy()
    train_df["TotalNights"] = train_df["StaysInWeekNights"] + train_df["StaysInWeekendNights"]

    saved: dict[str, Path] = {}

    # 1. Training-only EDA overview (strictly 31,007 train rows — zero val/test leakage)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    sns.countplot(data=train_df, x="IsCanceled", hue="IsCanceled", palette="deep", legend=False, ax=axes[0, 0])
    axes[0, 0].set_xticks([0, 1], ["Not Canceled", "Canceled"])
    axes[0, 0].set(title="Training Cancellation Balance (n=31,007)", xlabel="", ylabel="Bookings")
    for c in axes[0, 0].containers:
        axes[0, 0].bar_label(c, fmt="%d", padding=2)

    p99 = float(train_df["ADR"].quantile(0.99))
    sns.histplot(data=train_df[train_df["ADR"] <= p99], x="ADR", bins=40, kde=True, ax=axes[0, 1])
    axes[0, 1].set(title=f"Training ADR Distribution (<= 99th pct: {p99:.1f})", xlabel="ADR", ylabel="Bookings")

    sns.histplot(data=train_df, x="LeadTime", hue="IsCanceled", bins=45, stat="density", common_norm=False, element="step", ax=axes[1, 0])
    axes[1, 0].set(title="Training LeadTime Density by Cancellation", xlabel="LeadTime (days)", ylabel="Density")

    sns.histplot(data=train_df[train_df["TotalNights"] <= 15], x="TotalNights", discrete=True, ax=axes[1, 1])
    axes[1, 1].set(title="Training Stay Length (<= 15 nights)", xlabel="Total Nights", ylabel="Bookings")

    fig.tight_layout()
    p1 = fig_dir / "eda_train_overview.png"
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved["eda_train_overview"] = p1

    # 2. Training-only correlation heatmap on approved booking-time numerics + targets
    num_cols = [
        "IsCanceled",
        "ADR",
        "LeadTime",
        "ArrivalDateYear",
        "ArrivalDateWeekNumber",
        "ArrivalDateDayOfMonth",
        "StaysInWeekendNights",
        "StaysInWeekNights",
        "TotalNights",
        "Adults",
        "Children",
        "Babies",
        "HasCompany",
    ]
    corr = train_df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, square=True, linewidths=0.4, ax=ax)
    ax.set_title("Training-Only Correlations (Approved Booking-Time Numerics + Targets)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    p2 = fig_dir / "eda_train_correlations.png"
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved["eda_train_correlations"] = p2

    # 3. Chronological split drift & validation LeadTime right-censoring panel
    combo = pd.concat(
        [splits[k].assign(Split=k) for k in ("train", "validation", "test")],
        ignore_index=True,
    )
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    sns.boxplot(data=combo, x="Split", y="LeadTime", showfliers=False, ax=axes[0])
    axes[0].set(title="LeadTime Distribution Across Splits\n(Val 6-Month Right-Censoring)", xlabel="", ylabel="LeadTime (days)")

    cancel_df = combo.groupby("Split", sort=False)["IsCanceled"].mean().reset_index()
    sns.barplot(data=cancel_df, x="Split", y="IsCanceled", hue="Split", legend=False, ax=axes[1])
    axes[1].set(title="Cancellation Base-Rate Shift", xlabel="", ylabel="Cancel Rate", ylim=(0, 0.55))
    for c in axes[1].containers:
        axes[1].bar_label(c, fmt="%.3f", padding=2)

    adr_df = combo[combo["ADR"] <= 400]
    sns.boxplot(data=adr_df, x="Split", y="ADR", showfliers=False, ax=axes[2])
    axes[2].set(title="ADR Price Drift Across Splits (+13.4% YoY)", xlabel="", ylabel="ADR (<= 400)")

    fig.tight_layout()
    p3 = fig_dir / "split_censoring_and_drift.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved["split_censoring_and_drift"] = p3

    return saved


def run_data_diagnostics(
    *,
    save_figures: bool = True,
) -> dict[str, Any]:
    """Run full deterministic cleaning audit, split diagnostics, and Seaborn EDA export."""
    _, _, audit_counts = regenerate_processed_datasets(write_csvs=False)
    splits = load_supervised_splits(verify=True)
    integrity = verify_split_integrity(splits)
    split_summary = compute_split_diagnostics(splits)

    train_df = splits["train"]
    anomalies = {
        "train_adr_over_500_count": int((train_df["ADR"] > 500).sum()),
        "train_adr_max": float(train_df["ADR"].max()),
        "train_babies_over_2_count": int((train_df["Babies"] > 2).sum()),
        "train_market_segment_undefined": int((train_df["MarketSegment"] == "Undefined").sum()),
        "train_distribution_channel_undefined": int((train_df["DistributionChannel"] == "Undefined").sum()),
    }

    save_comparison_table(split_summary, "data_quality", "split_diagnostics.csv")
    report_payload = {
        "cleaning_audit": audit_counts,
        "split_integrity": integrity,
        "train_anomalies": anomalies,
    }
    save_json_report(report_payload, "data_quality", "audit_summary.json")

    figures: dict[str, str] = {}
    if save_figures:
        figs = generate_eda_and_split_figures(splits)
        figures = {k: str(v) for k, v in figs.items()}

    return {
        "cleaning_audit": audit_counts,
        "split_integrity": integrity,
        "train_anomalies": anomalies,
        "split_summary": split_summary,
        "figures": figures,
    }
