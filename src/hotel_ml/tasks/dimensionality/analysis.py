"""Leakage-free PCA explained variance and supervised LDA representation comparisons."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from hotel_ml.evaluation import evaluate_classification
from hotel_ml.preprocessing import build_supervised_preprocessor


def compute_pca_variance_profile(
    x_train: pd.DataFrame,
    *,
    include_arrival_year: bool = False,
    min_agent_frequency: int = 50,
) -> dict[str, Any]:
    """Fit scaled preprocessing + PCA on training data only and report retained components."""
    pipe = Pipeline(
        steps=[
            (
                "prep",
                build_supervised_preprocessor(
                    include_arrival_year=include_arrival_year,
                    include_arrival_month=True,
                    add_cyclical_calendar=True,
                    add_stay_guest_ratios=True,
                    scale_numeric=True,
                    sparse_output=False,
                    min_agent_frequency=min_agent_frequency,
                    min_low_card_frequency=5,
                ),
            ),
            ("pca", PCA()),
        ]
    )
    pipe.fit(x_train)
    pca: PCA = pipe.named_steps["pca"]
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    n_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    n_95 = int(np.searchsorted(cum_var, 0.95) + 1)
    return {
        "n_features": int(cum_var.shape[0]),
        "n_components_90": min(n_90, int(cum_var.shape[0])),
        "n_components_95": min(n_95, int(cum_var.shape[0])),
        "cumulative_variance": cum_var.tolist(),
    }


def compare_classification_representations(
    x_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    x_val: pd.DataFrame,
    y_val: pd.Series | np.ndarray,
    *,
    estimator: Any | None = None,
    min_agent_frequency: int = 50,
    pca_variance: float = 0.95,
) -> pd.DataFrame:
    """Compare Original, PCA, and supervised 1D LDA pipelines fit strictly on training rows."""
    base_est = (
        estimator
        if estimator is not None
        else LogisticRegression(max_iter=1000, random_state=42)
    )
    y_tr = np.asarray(y_train, dtype=int)
    y_va = np.asarray(y_val, dtype=int)

    def _make_prep() -> Any:
        return build_supervised_preprocessor(
            include_arrival_year=False,
            include_arrival_month=True,
            add_cyclical_calendar=True,
            add_stay_guest_ratios=True,
            scale_numeric=True,
            sparse_output=False,
            min_agent_frequency=min_agent_frequency,
            min_low_card_frequency=5,
        )

    configs: list[tuple[str, list[tuple[str, Any]]]] = [
        ("original", [("prep", _make_prep()), ("model", clone(base_est))]),
        (
            f"pca_{int(pca_variance * 100)}",
            [
                ("prep", _make_prep()),
                ("dr", PCA(n_components=pca_variance, random_state=42)),
                ("model", clone(base_est)),
            ],
        ),
        (
            "lda_1d",
            [
                ("prep", _make_prep()),
                ("dr", LinearDiscriminantAnalysis(n_components=1)),
                ("model", clone(base_est)),
            ],
        ),
    ]

    rows: list[dict[str, Any]] = []
    for name, steps in configs:
        pipe = Pipeline(steps=steps)
        t0 = time.perf_counter()
        pipe.fit(x_train, y_tr)
        fit_sec = time.perf_counter() - t0
        y_prob = pipe.predict_proba(x_val)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)
        metrics = evaluate_classification(y_va, y_pred, y_prob)
        n_dims = int(
            pipe.named_steps["dr"].n_components_
            if "dr" in pipe.named_steps and hasattr(pipe.named_steps["dr"], "n_components_")
            else (1 if name == "lda_1d" else pipe.named_steps["prep"].transform(x_train[:1]).shape[1])
        )
        rows.append(
            {
                "representation": name,
                "n_components": n_dims,
                "fit_seconds": round(fit_sec, 4),
                "accuracy": metrics["accuracy"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
            }
        )
    return pd.DataFrame(rows)
