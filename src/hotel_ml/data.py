from dataclasses import dataclass

import pandas as pd

from hotel_ml.config import resolve_path

APPROVED_INPUT_COLUMNS = (
    "LeadTime", "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "ArrivalDate", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "Meal", "MarketSegment",
    "DistributionChannel", "ReservedRoomType", "Agent", "CustomerType", "HasCompany",
)

TARGET_COLUMNS = ("ADR", "IsCanceled")

FORBIDDEN_COLUMNS = {
    "ReservationStatus", "ReservationStatusDate", "Country", "AssignedRoomType",
    "BookingChanges", "DepositType", "DaysInWaitingList", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled", "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
}

NUMERICAL_CLEAN_COLUMNS = (
    "IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights", "Adults",
    "Children", "Babies", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "BookingChanges", "DaysInWaitingList", "ADR",
    "RequiredCarParkingSpaces", "TotalOfSpecialRequests", "HasCompany",
)

STATUS_TO_CANCELED = {"Check-Out": 0, "Canceled": 1, "No-Show": 1}
SPLIT_NAMES = ("train", "validation", "test", "final_train")

VALIDATION_START = pd.Timestamp("2016-07-01")
TEST_START = pd.Timestamp("2017-01-01")
TEST_END = pd.Timestamp("2017-05-01")


@dataclass
class TemporalMetadata:
    booking_dates: pd.Series
    planned_departure_dates: pd.Series
    outcome_dates: pd.Series


@dataclass
class TaskDatasets:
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


def load_raw_h2(raw_path="data/raw/H2.csv"):
    return pd.read_csv(resolve_path(raw_path), dtype="string", keep_default_na=False)


def clean_raw_h2(raw_df):
    df = raw_df.copy()
    audit = {"raw_rows": len(df)}

    for col in df.select_dtypes(include=["string", "object"]).columns:
        df[col] = df[col].astype("string").str.strip()

    df["Children"] = df["Children"].replace("NA", pd.NA)
    df["Country"] = df["Country"].replace("NULL", "unknown")
    df["Agent"] = df["Agent"].replace("NULL", "no agent")
    df["HasCompany"] = df["Company"].ne("NULL").astype("int64")
    df = df.drop(columns=["Company"])

    for col in NUMERICAL_CLEAN_COLUMNS:
        vals = pd.to_numeric(df[col])
        if col == "ADR" or vals.isna().any():
            dtype = "float64"
        else:
            dtype = "int64"
        df[col] = vals.astype(dtype)

    mask = df["Adults"] > 0
    audit["removed_no_adults"] = int((~mask).sum())
    df = df.loc[mask]

    mask = (df["StaysInWeekNights"] + df["StaysInWeekendNights"]) > 0
    audit["removed_no_nights"] = int((~mask).sum())
    df = df.loc[mask]

    mask = df["ADR"] >= 0
    audit["removed_negative_adr"] = int((~mask).sum())
    df = df.loc[mask]

    mask = df["IsCanceled"].eq(df["ReservationStatus"].map(STATUS_TO_CANCELED))
    audit["removed_status_conflict"] = int((~mask).sum())
    df = df.loc[mask].reset_index(drop=True)

    audit["cleaned_rows"] = len(df)
    audit["total_removed"] = audit["raw_rows"] - audit["cleaned_rows"]

    status_dates = pd.to_datetime(df["ReservationStatusDate"])
    df = df.drop(columns=["ReservationStatus", "ReservationStatusDate"])
    date_str = (
        df["ArrivalDateYear"].astype("string")
        + "-"
        + df["ArrivalDateMonth"].astype("string")
        + "-"
        + df["ArrivalDateDayOfMonth"].astype("string")
    )
    df["ArrivalDate"] = pd.to_datetime(date_str, format="%Y-%B-%d")
    return df, status_dates, audit


def compute_temporal_metadata(cleaned_df, status_dates):
    arrival = pd.to_datetime(cleaned_df["ArrivalDate"])
    booking_dates = arrival - pd.to_timedelta(cleaned_df["LeadTime"], unit="D")
    nights = cleaned_df["StaysInWeekNights"] + cleaned_df["StaysInWeekendNights"]
    departure_dates = arrival + pd.to_timedelta(nights, unit="D")
    outcome_dates = pd.concat([pd.to_datetime(status_dates), departure_dates], axis=1).max(axis=1)
    return TemporalMetadata(booking_dates, departure_dates, outcome_dates)


def build_chronological_splits(
    cleaned_df,
    metadata,
    validation_start=VALIDATION_START,
    test_start=TEST_START,
    test_end=TEST_END,
):
    bd = metadata.booking_dates
    od = metadata.outcome_dates
    masks = {
        "train": (bd < validation_start) & (od < validation_start),
        "validation": (bd >= validation_start) & (bd < test_start) & (od < test_start),
        "test": (bd >= test_start) & (bd < test_end),
        "final_train": (bd < test_start) & (od < test_start),
    }
    cols = list(APPROVED_INPUT_COLUMNS) + list(TARGET_COLUMNS)
    splits = {}
    for name, mask in masks.items():
        idx = bd.loc[mask].sort_values(kind="stable").index
        splits[name] = cleaned_df.loc[idx, cols].reset_index(drop=True)
    return splits


def assert_no_forbidden_columns(columns, allow_targets=False):
    cols = set(columns)
    bad = cols & FORBIDDEN_COLUMNS
    if bad:
        raise ValueError(f"Forbidden columns detected: {sorted(bad)}")
    if not allow_targets and (cols & set(TARGET_COLUMNS)):
        raise ValueError(f"Target columns found in features: {sorted(cols & set(TARGET_COLUMNS))}")


def _exact_overlap(left, right, cols):
    merged = right[cols].merge(left[cols].drop_duplicates(), on=cols, how="left", indicator=True)
    return int(merged["_merge"].eq("both").sum())


def _booking_dates(df):
    return pd.to_datetime(df["ArrivalDate"]) - pd.to_timedelta(df["LeadTime"], unit="D")


def verify_split_integrity(splits):
    feat_cols = list(APPROVED_INPUT_COLUMNS)
    tr, va, te, ft = splits["train"], splits["validation"], splits["test"], splits["final_train"]
    chronological_ok = bool(
        _booking_dates(tr).max() < VALIDATION_START
        and _booking_dates(va).min() >= VALIDATION_START
        and _booking_dates(va).max() < TEST_START
        and _booking_dates(ft).max() < TEST_START
        and _booking_dates(te).min() >= TEST_START
        and _booking_dates(te).max() < TEST_END
    )
    return {
        "train_rows": len(tr),
        "validation_rows": len(va),
        "test_rows": len(te),
        "final_train_rows": len(ft),
        "train_val_exact_overlap": _exact_overlap(tr, va, feat_cols),
        "train_test_exact_overlap": _exact_overlap(tr, te, feat_cols),
        "final_train_test_exact_overlap": _exact_overlap(ft, te, feat_cols),
        "chronological_boundaries_ok": chronological_ok,
    }


def regenerate_processed_datasets(raw_path="data/raw/H2.csv", processed_dir="data/processed", write_csvs=False):
    cleaned_df, status_dates, audit = clean_raw_h2(load_raw_h2(raw_path))
    metadata = compute_temporal_metadata(cleaned_df, status_dates)
    splits = build_chronological_splits(cleaned_df, metadata)
    if write_csvs:
        out_dir = resolve_path(processed_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cleaned_df.to_csv(out_dir / "H2.csv", index=False)
        for name, part in splits.items():
            part.to_csv(out_dir / f"{name}.csv", index=False)
    return cleaned_df, splits, audit


def load_cleaned_h2(processed_dir="data/processed"):
    return pd.read_csv(resolve_path(processed_dir) / "H2.csv", parse_dates=["ArrivalDate"])


def load_supervised_splits(processed_dir="data/processed", verify=True):
    base = resolve_path(processed_dir)
    splits = {}
    for name in SPLIT_NAMES:
        df = pd.read_csv(base / f"{name}.csv", parse_dates=["ArrivalDate"])
        df["Agent"] = df["Agent"].astype(str).str.strip()
        splits[name] = df

    if verify:
        rep = verify_split_integrity(splits)
        assert rep["chronological_boundaries_ok"], f"Bad chronological split: {rep}"
        assert rep["train_val_exact_overlap"] == 0
        assert rep["train_test_exact_overlap"] == 0
        assert rep["final_train_test_exact_overlap"] == 0
    return splits


def load_task_datasets(task, processed_dir="data/processed"):
    if task == "regression":
        target_col = "ADR"
    else:
        target_col = "IsCanceled"
    splits = load_supervised_splits(processed_dir=processed_dir, verify=True)

    def _xy(part):
        X = part.drop(columns=list(TARGET_COLUMNS)).copy()
        assert_no_forbidden_columns(X.columns, allow_targets=False)
        return X, part[target_col].copy()

    X_tr, y_tr = _xy(splits["train"])
    X_va, y_va = _xy(splits["validation"])
    X_ft, y_ft = _xy(splits["final_train"])
    X_te, y_te = _xy(splits["test"])
    return TaskDatasets(task, target_col, X_tr, y_tr, X_va, y_va, X_ft, y_ft, X_te, y_te)
