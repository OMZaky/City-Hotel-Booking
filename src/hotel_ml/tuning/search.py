"""Unified chronological hyperparameter search utilities."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from hotel_ml.data.splits import build_predefined_holdout_split


@dataclass(frozen=True)
class SearchSummary:
    """Structured summary of a chronological hyperparameter tuning run."""

    best_params: dict[str, Any]
    best_score: float
    scoring: str
    strategy: str
    n_candidates: int
    search_seconds: float
    cv_results_df: pd.DataFrame


def run_chronological_search(
    estimator: BaseEstimator,
    param_space: dict[str, Any] | list[dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    scoring: str,
    strategy: str = "randomized",
    n_iter: int = 25,
    random_state: int = 42,
    n_jobs: int = -1,
    cv: Any | None = None,
) -> SearchSummary:
    """Run hyperparameter search strictly using chronological validation (never shuffled KFold).

    By default evaluates candidates on `PredefinedSplit` (`train` -> `validation`) with
    `refit=False` and `error_score="raise"` so invalid parameter combinations fail loudly
    rather than silently producing NaN scores.
    """
    if cv is None:
        X_dev, predefined_cv = build_predefined_holdout_split(X_train, X_val)
        y_dev = pd.concat([y_train, y_val], axis=0, ignore_index=True)
        cv_obj = predefined_cv
    else:
        X_dev = X_train
        y_dev = y_train
        cv_obj = cv

    t0 = time.perf_counter()
    if strategy == "grid":
        search = GridSearchCV(
            estimator=estimator,
            param_grid=param_space,
            scoring=scoring,
            cv=cv_obj,
            n_jobs=n_jobs,
            refit=False,
            error_score="raise",
            return_train_score=True,
        )
    elif strategy == "randomized":
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_space,
            n_iter=n_iter,
            scoring=scoring,
            cv=cv_obj,
            random_state=random_state,
            n_jobs=n_jobs,
            refit=False,
            error_score="raise",
            return_train_score=True,
        )
    else:
        raise ValueError(f"Unsupported search strategy '{strategy}'. Use 'grid' or 'randomized'.")

    search.fit(X_dev, y_dev)
    elapsed = time.perf_counter() - t0

    results_df = pd.DataFrame(search.cv_results_).sort_values("rank_test_score").reset_index(drop=True)
    if not np.isfinite(search.best_score_):
        raise RuntimeError(f"Non-finite best_score_ encountered during search: {search.best_score_}")

    return SearchSummary(
        best_params=dict(search.best_params_),
        best_score=float(search.best_score_),
        scoring=scoring,
        strategy=strategy,
        n_candidates=len(results_df),
        search_seconds=float(elapsed),
        cv_results_df=results_df,
    )
