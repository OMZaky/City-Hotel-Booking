"""Data loading, deterministic cleaning, and chronological splitting for H2."""

from hotel_ml.data.cleaning import (
    APPROVED_INPUT_COLUMNS,
    FORBIDDEN_COLUMNS,
    NUMERICAL_CLEAN_COLUMNS,
    TARGET_COLUMNS,
    clean_raw_h2,
    compute_temporal_metadata,
)
from hotel_ml.data.diagnostics import (
    compute_split_diagnostics,
    generate_eda_and_split_figures,
    run_data_diagnostics,
)
from hotel_ml.data.loader import (
    load_cleaned_h2,
    load_raw_h2,
    load_supervised_splits,
    load_task_datasets,
    regenerate_processed_datasets,
)
from hotel_ml.data.splits import (
    TEST_END,
    TEST_START,
    VALIDATION_START,
    assert_no_forbidden_columns,
    build_chronological_splits,
    build_expanding_calendar_folds,
    build_predefined_holdout_split,
    verify_split_integrity,
)

__all__ = [
    "APPROVED_INPUT_COLUMNS",
    "FORBIDDEN_COLUMNS",
    "NUMERICAL_CLEAN_COLUMNS",
    "TARGET_COLUMNS",
    "TEST_END",
    "TEST_START",
    "VALIDATION_START",
    "assert_no_forbidden_columns",
    "build_chronological_splits",
    "build_expanding_calendar_folds",
    "build_predefined_holdout_split",
    "clean_raw_h2",
    "compute_split_diagnostics",
    "compute_temporal_metadata",
    "generate_eda_and_split_figures",
    "load_cleaned_h2",
    "load_raw_h2",
    "load_supervised_splits",
    "load_task_datasets",
    "regenerate_processed_datasets",
    "run_data_diagnostics",
    "verify_split_integrity",
]
