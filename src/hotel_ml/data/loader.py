"""Dataset I/O and task-specific (X, y) loaders enforcing the booking-time contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from hotel_ml.config import resolve_path
from hotel_ml.data.cleaning import (
    APPROVED_INPUT_COLUMNS,
    TARGET_COLUMNS,
    clean_raw_h2,
    compute_temporal_metadata,
)
from hotel_ml.data.splits import (
    assert_no_forbidden_columns,
    build_chronological_splits,
    verify_split_integrity,
)

SPLIT_NAMES: tuple[str, ...] = ("train", "validation", "test", "final_train")


@dataclass(frozen=True)
class TaskDatasets:
    """Standardized supervised datasets for a single task (`ADR` or `IsCanceled`)."""

    task: str
    target_col: str
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_final_train: pd.DataFrame
    y_final_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def load_raw_h2(raw_path: str | Path = "data/raw/H2.csv") -> pd.DataFrame:
    """Load raw City Hotel (H2.csv) preserving literal `NA` / `NULL` strings."""
    path = resolve_path(raw_path)
    return pd.read_csv(path, dtype="string", keep_default_na=False)


def regenerate_processed_datasets(
    raw_path: str | Path = "data/raw/H2.csv",
    processed_dir: str | Path = "data/processed",
    *,
    write_csvs: bool = False,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame], dict[str, int]]:
    """Run deterministic cleaning & chronological split directly from raw `H2.csv`.

    `write_csvs` defaults to False so calling this in tests/pipelines never mutates
    existing shared CSVs unless explicitly requested.
    """
    raw_df = load_raw_h2(raw_path)
    cleaned_df, status_dates, audit_counts = clean_raw_h2(raw_df)
    metadata = compute_temporal_metadata(cleaned_df, status_dates)
    splits = build_chronological_splits(cleaned_df, metadata)

    if write_csvs:
        out_dir = resolve_path(processed_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(out_dir / "H2.csv", index=False)
        for name, part in splits.items():
            part.to_csv(out_dir / f"{name}.csv", index=False)

    return cleaned_df, splits, audit_counts


def load_cleaned_h2(processed_dir: str | Path = "data/processed") -> pd.DataFrame:
    """Load the complete cleaned H2 table (`78,676 x 30`) with parsed `ArrivalDate`."""
    path = resolve_path(processed_dir) / "H2.csv"
    df = pd.read_csv(path, parse_dates=["ArrivalDate"])
    return df


def load_supervised_splits(
    processed_dir: str | Path = "data/processed",
    *,
    verify: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load `train`, `validation`, `test`, and `final_train` CSVs with parsed dates."""
    base = resolve_path(processed_dir)
    splits: dict[str, pd.DataFrame] = {}
    for name in SPLIT_NAMES:
        df = pd.read_csv(base / f"{name}.csv", parse_dates=["ArrivalDate"])
        # Ensure Agent remains clean string (not parsed as mixed float/str)
        df["Agent"] = df["Agent"].astype(str).str.strip()
        splits[name] = df

    if verify:
        report = verify_split_integrity(splits)
        if not report["chronological_boundaries_ok"]:
            raise RuntimeError(f"Chronological split integrity check failed: {report}")
        if (
            report["train_val_exact_overlap"] > 0
            or report["train_test_exact_overlap"] > 0
            or report["final_train_test_exact_overlap"] > 0
        ):
            raise RuntimeError(f"Cross-split exact duplicate overlap detected: {report}")

    return splits


def load_task_datasets(
    task: str,
    processed_dir: str | Path = "data/processed",
) -> TaskDatasets:
    """Return strictly leakage-free (X, y) splits for `regression` or `classification`.

    Neither `ADR` nor `IsCanceled` is ever present in X.
    """
    if task == "regression":
        target_col = "ADR"
    elif task == "classification":
        target_col = "IsCanceled"
    else:
        raise ValueError(f"Unsupported supervised task '{task}'. Choose 'regression' or 'classification'.")

    splits = load_supervised_splits(processed_dir=processed_dir, verify=True)

    def _xy(part: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
        X = part.drop(columns=list(TARGET_COLUMNS)).copy()
        assert_no_forbidden_columns(X.columns, allow_targets=False)
        if list(X.columns) != list(APPROVED_INPUT_COLUMNS):
            raise ValueError(f"Unexpected input columns: {list(X.columns)}")
        y = part[target_col].copy()
        return X, y

    X_tr, y_tr = _xy(splits["train"])
    X_va, y_va = _xy(splits["validation"])
    X_ft, y_ft = _xy(splits["final_train"])
    X_te, y_te = _xy(splits["test"])

    return TaskDatasets(
        task=task,
        target_col=target_col,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        X_final_train=X_ft,
        y_final_train=y_ft,
        X_test=X_te,
        y_test=y_te,
    )
