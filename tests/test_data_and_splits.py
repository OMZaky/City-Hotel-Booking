"""Leakage-prevention, schema, and chronological split integrity tests."""

from __future__ import annotations

import pandas as pd
import pytest

from hotel_ml.config import load_base_config, load_task_config
from hotel_ml.data import (
    APPROVED_INPUT_COLUMNS,
    FORBIDDEN_COLUMNS,
    TARGET_COLUMNS,
    TEST_START,
    assert_no_forbidden_columns,
    build_expanding_calendar_folds,
    clean_raw_h2,
    compute_temporal_metadata,
    load_raw_h2,
    load_supervised_splits,
    load_task_datasets,
    regenerate_processed_datasets,
    verify_split_integrity,
)


def test_configs_load_cleanly() -> None:
    base = load_base_config()
    assert base["project"]["version"] == "v1"
    assert base["project"]["random_state"] == 42
    assert tuple(base["schema"]["approved_inputs"]) == APPROVED_INPUT_COLUMNS

    for task in ("regression", "classification", "clustering", "dimensionality"):
        cfg = load_task_config(task)
        assert cfg["task"] == task
        assert cfg["random_state"] == 42


def test_deterministic_cleaning_and_split_reproduces_shared_csvs_exactly() -> None:
    cleaned_df, regen_splits, audit = regenerate_processed_datasets(write_csvs=False)

    assert audit["raw_rows"] == 79_330
    assert audit["removed_no_adults"] == 390
    assert audit["removed_no_nights"] == 264
    assert audit["removed_negative_adr"] == 0
    assert audit["removed_status_conflict"] == 0
    assert audit["cleaned_rows"] == 78_676
    assert cleaned_df.shape == (78_676, 30)

    assert len(regen_splits["train"]) == 31_007
    assert len(regen_splits["validation"]) == 9_272
    assert len(regen_splits["test"]) == 13_321
    assert len(regen_splits["final_train"]) == 50_912

    disk_splits = load_supervised_splits(verify=True)
    for name in ("train", "validation", "test", "final_train"):
        assert len(regen_splits[name]) == len(disk_splits[name])
        assert list(regen_splits[name].columns) == list(disk_splits[name].columns)
        # Verify exact target alignment row-by-row
        assert regen_splits[name]["ADR"].equals(disk_splits[name]["ADR"])
        assert regen_splits[name]["IsCanceled"].equals(disk_splits[name]["IsCanceled"])


def test_split_integrity_zero_leakage_and_chronological_boundaries() -> None:
    splits = load_supervised_splits(verify=True)
    report = verify_split_integrity(splits)

    assert report["chronological_boundaries_ok"] is True
    assert report["train_val_exact_overlap"] == 0
    assert report["train_test_exact_overlap"] == 0
    assert report["final_train_test_exact_overlap"] == 0


def test_task_loaders_enforce_contract_and_block_cross_task_targets() -> None:
    for task, expected_target in (("regression", "ADR"), ("classification", "IsCanceled")):
        ds = load_task_datasets(task)
        assert ds.target_col == expected_target
        for X in (ds.X_train, ds.X_val, ds.X_final_train, ds.X_test):
            assert tuple(X.columns) == APPROVED_INPUT_COLUMNS
            assert not (set(X.columns) & set(FORBIDDEN_COLUMNS))
            assert not (set(X.columns) & set(TARGET_COLUMNS))

    with pytest.raises(ValueError, match="Forbidden"):
        assert_no_forbidden_columns(["LeadTime", "DepositType"])
    with pytest.raises(ValueError, match="Target"):
        assert_no_forbidden_columns(["LeadTime", "ADR"], allow_targets=False)


def test_expanding_calendar_folds_respect_outcome_and_test_boundaries() -> None:
    raw_df = load_raw_h2()
    cleaned_df, status_dates, _ = clean_raw_h2(raw_df)
    meta = compute_temporal_metadata(cleaned_df, status_dates)
    folds = build_expanding_calendar_folds(cleaned_df, meta)

    assert len(folds) == 4
    prev_train_size = 0
    for tr_idx, va_idx in folds:
        assert len(tr_idx) > prev_train_size
        prev_train_size = len(tr_idx)
        # Strictly disjoint indices
        assert len(set(tr_idx) & set(va_idx)) == 0
        # Training outcomes strictly precede validation booking dates
        assert meta.outcome_dates.iloc[tr_idx].max() < meta.booking_dates.iloc[va_idx].min()
        # Validation outcomes never leak into test period
        assert meta.outcome_dates.iloc[va_idx].max() < TEST_START
