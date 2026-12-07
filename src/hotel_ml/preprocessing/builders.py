"""Reusable ColumnTransformer and Pipeline builders (fit strictly on training data)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from hotel_ml.features.transformers import BookingFeatureEngineer


class NonNegativeRegressor(BaseEstimator, RegressorMixin):
    """Wraps a regressor so predicted ADR values are clamped to >= 0."""

    def __init__(self, estimator=None, min_value: float = 0.0) -> None:
        self.estimator = estimator
        self.min_value = min_value

    def fit(self, X, y, sample_weight=None, **fit_params):
        self.estimator_ = clone(self.estimator)
        if sample_weight is not None:
            fit_params["sample_weight"] = sample_weight
        self.estimator_.fit(X, y, **fit_params)
        return self

    def predict(self, X) -> np.ndarray:
        preds = self.estimator_.predict(X)
        return np.clip(preds, self.min_value, None)


class ResidualHybridRegressor(BaseEstimator, RegressorMixin):
    """Two-stage additive regressor: linear trend model plus non-linear residual booster."""

    def __init__(self, linear_estimator=None, residual_estimator=None, min_value: float = 0.0) -> None:
        self.linear_estimator = linear_estimator
        self.residual_estimator = residual_estimator
        self.min_value = min_value

    def _fit_stage(self, estimator, X, target, sample_weight) -> None:
        if sample_weight is None:
            estimator.fit(X, target)
        elif isinstance(estimator, Pipeline) and "model" in estimator.named_steps:
            estimator.fit(X, target, model__sample_weight=sample_weight)
        else:
            estimator.fit(X, target, sample_weight=sample_weight)

    def fit(self, X, y, sample_weight=None):
        y_arr = np.asarray(y, dtype=float)
        self.linear_estimator_ = clone(self.linear_estimator)
        self.residual_estimator_ = clone(self.residual_estimator)
        self._fit_stage(self.linear_estimator_, X, y_arr, sample_weight)
        residuals = y_arr - np.asarray(self.linear_estimator_.predict(X), dtype=float)
        self._fit_stage(self.residual_estimator_, X, residuals, sample_weight)
        return self

    def predict_components(self, X) -> tuple[np.ndarray, np.ndarray]:
        linear_pred = np.asarray(self.linear_estimator_.predict(X), dtype=float)
        residual_pred = np.asarray(self.residual_estimator_.predict(X), dtype=float)
        return linear_pred, residual_pred

    def predict(self, X) -> np.ndarray:
        linear_pred, residual_pred = self.predict_components(X)
        return np.clip(linear_pred + residual_pred, self.min_value, None)


def _clip_non_negative_log1p(X: np.ndarray) -> np.ndarray:
    """Top-level picklable log1p helper safe for non-negative skewed features."""
    return np.log1p(np.clip(X, a_min=0.0, a_max=None))


def apply_training_target_cap(
    X_train: "pd.DataFrame",
    y_train: "pd.Series",
    *,
    upper_cap: float | None = 1000.0,
    mode: str = "drop",
) -> tuple["pd.DataFrame", "pd.Series", int]:
    """Handle extreme corrupt target values (e.g., ADR=5400) strictly on TRAINING data.

    Never call this on validation or test splits; evaluation must always run against
    unmodified validation/test targets.
    """
    if upper_cap is None:
        return X_train, y_train, 0

    exceed_mask = y_train > upper_cap
    n_affected = int(exceed_mask.sum())
    if n_affected == 0:
        return X_train, y_train, 0

    if mode == "drop":
        keep = ~exceed_mask
        return X_train.loc[keep].reset_index(drop=True), y_train.loc[keep].reset_index(drop=True), n_affected
    if mode == "clip":
        return X_train.copy(), y_train.clip(upper=upper_cap), n_affected
    raise ValueError(f"Unsupported mode '{mode}'. Choose 'drop' or 'clip'.")


def compute_recency_weights(
    X: pd.DataFrame,
    *,
    half_life_days: float | None = 90.0,
) -> np.ndarray | None:
    """Compute exponential recency weights strictly from booking dates in `X`."""
    if half_life_days is None:
        return None
    booking_dates = pd.to_datetime(X["ArrivalDate"]) - pd.to_timedelta(X["LeadTime"], unit="D")
    age_days = (booking_dates.max() - booking_dates).dt.days.to_numpy(dtype=float)
    age_days = np.clip(age_days, a_min=0.0, a_max=None)
    return np.exp(-np.log(2.0) * age_days / float(half_life_days))


def build_supervised_preprocessor(
    *,
    include_arrival_year: bool = True,
    include_arrival_month: bool = True,
    add_cyclical_calendar: bool = True,
    add_stay_guest_ratios: bool = True,
    scale_numeric: bool = True,
    sparse_output: bool = False,
    min_agent_frequency: int | float | None = 50,
    min_low_card_frequency: int | float | None = 5,
    drop_collinear_totals: bool = False,
) -> Pipeline:
    """Build a complete leakage-free preprocessing pipeline for Regression or Classification.

    Parameters
    ----------
    scale_numeric:
        True for linear/Ridge/LogReg/KNN/MLP/PCA/LDA; False for tree ensembles.
    sparse_output:
        Keep False (dense) for PCA, LDA, MLP, KNN (avoids sparse Euclidean issues).
    min_agent_frequency:
        Frequency threshold for grouping rare `Agent` IDs strictly on training folds.
    drop_collinear_totals:
        Optional guard for unregularized linear models (not needed for Ridge/LogReg).
    """
    fe = BookingFeatureEngineer(
        include_arrival_year=include_arrival_year,
        add_cyclical_calendar=add_cyclical_calendar,
        add_stay_guest_ratios=add_stay_guest_ratios,
        drop_raw_date=True,
    )
    num_cols, cat_cols = fe.get_output_column_groups()
    if drop_collinear_totals:
        num_cols = [c for c in num_cols if c not in ("TotalNights", "TotalGuests")]

    low_card_cats = [
        c for c in cat_cols
        if c != "Agent" and (include_arrival_month or c != "ArrivalDateMonth")
    ]
    high_card_cats = ["Agent"] if "Agent" in cat_cols else []

    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    low_cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=min_low_card_frequency,
                    sparse_output=sparse_output,
                ),
            ),
        ]
    )

    transformers: list[tuple[str, object, list[str]]] = [
        ("num", Pipeline(num_steps), num_cols),
        ("cat_low", low_cat_pipe, low_card_cats),
    ]

    if high_card_cats:
        agent_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="no agent")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        min_frequency=min_agent_frequency,
                        sparse_output=sparse_output,
                    ),
                ),
            ]
        )
        transformers.append(("cat_agent", agent_pipe, high_card_cats))

    ct = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0 if not sparse_output else 0.3,
    )

    return Pipeline(steps=[("features", fe), ("transform", ct)])


def build_clustering_preprocessor(
    numerical_cols: list[str],
    categorical_cols: list[str],
    *,
    binary_cols: list[str] | None = None,
    log1p_cols: list[str] | None = None,
    use_log1p: bool = True,
    scale_binary: bool = False,
) -> ColumnTransformer:
    """Build an unsupervised preprocessing transformer for mixed booking attributes."""
    binary_cols = list(binary_cols or [])
    log_set = set(log1p_cols or []) if use_log1p else set()

    log_num_cols = [c for c in numerical_cols if c in log_set]
    plain_num_cols = [c for c in numerical_cols if c not in log_set]

    transformers: list[tuple[str, object, list[str]]] = []

    if log_num_cols:
        transformers.append(
            (
                "num_log",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("log1p", FunctionTransformer(_clip_non_negative_log1p, feature_names_out="one-to-one")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                log_num_cols,
            )
        )

    if plain_num_cols:
        transformers.append(
            (
                "num_plain",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                plain_num_cols,
            )
        )

    if binary_cols:
        bin_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="most_frequent"))]
        if scale_binary:
            bin_steps.append(("scaler", StandardScaler()))
        transformers.append(("binary", Pipeline(bin_steps), binary_cols))

    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
                        (
                            "onehot",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                list(categorical_cols),
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0)
