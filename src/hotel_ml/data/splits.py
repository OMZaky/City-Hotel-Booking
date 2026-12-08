"""Chronological booking-time splitting, expanding calendar CV, and leakage checks."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.model_selection import PredefinedSplit

from hotel_ml.data.cleaning import (
    APPROVED_INPUT_COLUMNS,
    FORBIDDEN_COLUMNS,
    TARGET_COLUMNS,
    TemporalMetadata,
)

VALIDATION_START = pd.Timestamp("2016-07-01")
TEST_START = pd.Timestamp("2017-01-01")
TEST_END = pd.Timestamp("2017-05-01")


def build_chronological_splits(
    cleaned_df: pd.DataFrame,
    metadata: TemporalMetadata,
    *,
    validation_start: pd.Timestamp = VALIDATION_START,
    test_start: pd.Timestamp = TEST_START,
    test_end: pd.Timestamp = TEST_END,
) -> dict[str, pd.DataFrame]:
    """Reproduce the four shared booking-time supervised partitions exactly."""
    booking_dates = metadata.booking_dates
    outcome_dates = metadata.outcome_dates

    masks = {
        "train": (booking_dates < validation_start) & (outcome_dates < validation_start),
        "validation": (
            (booking_dates >= validation_start)
            & (booking_dates < test_start)
            & (outcome_dates < test_start)
        ),
        "test": (booking_dates >= test_start) & (booking_dates < test_end),
        "final_train": (booking_dates < test_start) & (outcome_dates < test_start),
    }

    export_cols = list(APPROVED_INPUT_COLUMNS) + list(TARGET_COLUMNS)
    splits: dict[str, pd.DataFrame] = {}
    for name, mask in masks.items():
        ordered_idx = booking_dates.loc[mask].sort_values(kind="stable").index
        splits[name] = cleaned_df.loc[ordered_idx, export_cols].reset_index(drop=True)
    return splits


def build_predefined_holdout_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> tuple[pd.DataFrame, PredefinedSplit]:
    """Concatenate train and validation with a sklearn `PredefinedSplit` (-1 train, 0 val)."""
    combined = pd.concat([train_df, val_df], axis=0, ignore_index=True)
    test_fold = np.concatenate(
        [np.full(len(train_df), -1, dtype=int), np.zeros(len(val_df), dtype=int)]
    )
    return combined, PredefinedSplit(test_fold=test_fold)


def build_expanding_calendar_folds(
    cleaned_df: pd.DataFrame,
    metadata: TemporalMetadata,
    cutoffs: Iterable[tuple[str, str]] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Build expanding-window calendar folds strictly inside the development period (< 2017-01-01).

    Each fold enforces:
      - train: booking_date < train_end AND outcome_date < train_end
      - val:   train_end <= booking_date < val_end AND outcome_date < val_end

    Returns positional index pairs into `cleaned_df` (which must have RangeIndex).
    """
    if cutoffs is None:
        cutoffs = [
            ("2016-01-01", "2016-04-01"),
            ("2016-04-01", "2016-07-01"),
            ("2016-07-01", "2016-10-01"),
            ("2016-10-01", "2017-01-01"),
        ]

    booking = metadata.booking_dates
    outcome = metadata.outcome_dates

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for train_end_str, val_end_str in cutoffs:
        train_end = pd.Timestamp(train_end_str)
        val_end = pd.Timestamp(val_end_str)
        if val_end > TEST_START:
            raise ValueError(
                f"CV fold val_end {val_end.date()} crosses TEST_START {TEST_START.date()}!"
            )

        tr_mask = (booking < train_end) & (outcome < train_end)
        va_mask = (booking >= train_end) & (booking < val_end) & (outcome < val_end)
        tr_idx = np.flatnonzero(tr_mask.to_numpy())
        va_idx = np.flatnonzero(va_mask.to_numpy())
        if len(tr_idx) == 0 or len(va_idx) == 0:
            continue
        folds.append((tr_idx, va_idx))
    return folds


def assert_no_forbidden_columns(
    columns: Iterable[str],
    *,
    allow_targets: bool = False,
) -> None:
    """Raise ValueError if any post-booking, outcome, or cross-task target column is present."""
    col_set = set(columns)
    bad = col_set & set(FORBIDDEN_COLUMNS)
    if bad:
        raise ValueError(f"Forbidden leakage-prone columns detected: {sorted(bad)}")
    if not allow_targets:
        bad_targets = col_set & set(TARGET_COLUMNS)
        if bad_targets:
            raise ValueError(f"Target columns found in feature matrix: {sorted(bad_targets)}")


def _exact_overlap_count(left: pd.DataFrame, right: pd.DataFrame, cols: list[str]) -> int:
    merged = right[cols].merge(
        left[cols].drop_duplicates(), on=cols, how="left", indicator=True
    )
    return int(merged["_merge"].eq("both").sum())


def verify_split_integrity(splits: dict[str, pd.DataFrame]) -> dict[str, int | bool]:
    """Run automated data-leakage and boundary checks across the four splits."""
    feat_cols = list(APPROVED_INPUT_COLUMNS)
    expected_cols = feat_cols + list(TARGET_COLUMNS)

    for name, part in splits.items():
        if list(part.columns) != expected_cols:
            raise ValueError(f"Split '{name}' schema mismatch: {list(part.columns)}")

    tr, va, te, ft = (
        splits["train"],
        splits["validation"],
        splits["test"],
        splits["final_train"],
    )

    tr_va_overlap = _exact_overlap_count(tr, va, feat_cols)
    tr_te_overlap = _exact_overlap_count(tr, te, feat_cols)
    ft_te_overlap = _exact_overlap_count(ft, te, feat_cols)

    def _booking_dates(d: pd.DataFrame) -> pd.Series:
        return pd.to_datetime(d["ArrivalDate"]) - pd.to_timedelta(d["LeadTime"], unit="D")

    tr_bd, va_bd, ft_bd, te_bd = (
        _booking_dates(tr),
        _booking_dates(va),
        _booking_dates(ft),
        _booking_dates(te),
    )

    chronological_ok = bool(
        tr_bd.max() < VALIDATION_START
        and va_bd.min() >= VALIDATION_START
        and va_bd.max() < TEST_START
        and ft_bd.max() < TEST_START
        and te_bd.min() >= TEST_START
        and te_bd.max() < TEST_END
    )

    return {
        "train_rows": len(tr),
        "validation_rows": len(va),
        "test_rows": len(te),
        "final_train_rows": len(ft),
        "train_val_exact_overlap": tr_va_overlap,
        "train_test_exact_overlap": tr_te_overlap,
        "final_train_test_exact_overlap": ft_te_overlap,
        "chronological_boundaries_ok": chronological_ok,
    }
