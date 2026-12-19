import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hotel_ml.config import get_figures_dir
from hotel_ml.data import APPROVED_INPUT_COLUMNS
from hotel_ml.evaluation import evaluate_regression
from hotel_ml.inference import load_model
from hotel_ml.registry import get_artifact_path, get_models
from hotel_ml.regression.train import TEAM_FEATURES, load_and_clean, split


def save_model_figures(spec, df, idx_te, y_te, x_te_clean, fig_dir):
    model = load_model("regression", spec.model_id)
    if spec.model_id in TEAM_FEATURES:
        preds = model.predict(df.loc[idx_te])
    else:
        preds = model.predict(x_te_clean)

    preds = np.clip(np.asarray(preds, dtype=float), 0.0, None)
    metrics = evaluate_regression(y_te, preds)
    r2 = metrics["r2"]
    rmse = metrics["rmse"]
    mae = metrics["mae"]

    # actual vs predicted scatter
    limit = float(max(np.max(y_te), np.max(preds))) * 1.03
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.scatter(y_te, preds, s=6, alpha=0.25)
    ax.plot([0, limit], [0, limit], "--", color="red", label="ideal y = x")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_xlabel("Actual ADR (EUR)")
    ax.set_ylabel("Predicted ADR (EUR)")
    ax.set_title(
        f"{spec.display_name} (test split)\nR2={r2:.4f}, RMSE=EUR {rmse:.2f}, MAE=EUR {mae:.2f}",
        fontsize=10,
    )
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / f"reg_{spec.model_id}_actual_vs_pred.png", dpi=150)
    plt.close(fig)

    # residuals histogram and residuals vs predicted
    residuals = y_te - preds
    res_mean = float(np.mean(residuals))
    res_std = float(np.std(residuals))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.3))
    ax1.hist(residuals, bins=50, color="steelblue", edgecolor="white", linewidth=0.4)
    ax1.axvline(0.0, color="red", linestyle="--", label="zero error")
    ax1.set_xlabel("Residual: actual - predicted (EUR)")
    ax1.set_ylabel("Bookings")
    ax1.set_title(f"Residual distribution (mean {res_mean:.2f}, std {res_std:.2f})", fontsize=10)
    ax1.legend(loc="upper right")

    ax2.scatter(preds, residuals, s=5, alpha=0.2, color="steelblue")
    ax2.axhline(0.0, color="red", linestyle="--")
    ax2.set_xlabel("Predicted ADR (EUR)")
    ax2.set_ylabel("Residual (EUR)")
    ax2.set_title("Residuals vs predicted ADR", fontsize=10)

    fig.suptitle(f"{spec.display_name}, 85/15 GroupShuffleSplit test set", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / f"reg_{spec.model_id}_residuals.png", dpi=150)
    plt.close(fig)


def save_regression_figures(model_ids=None):
    fig_dir = get_figures_dir()
    df, dup_id, _ = load_and_clean()
    _idx_tr, idx_te = split(df, dup_id)
    y_te = df.loc[idx_te, "ADR"].to_numpy()
    x_te_clean = df.loc[idx_te, list(APPROVED_INPUT_COLUMNS)].copy()

    specs = get_models("regression")
    if model_ids is not None:
        selected = set(model_ids)
    else:
        selected = set()
        for s in specs:
            selected.add(s.model_id)

    for spec in specs:
        if spec.model_id in selected and get_artifact_path(spec).exists():
            save_model_figures(spec, df, idx_te, y_te, x_te_clean, fig_dir)
    print("saved regression figures to", fig_dir)


if __name__ == "__main__":
    save_regression_figures()
