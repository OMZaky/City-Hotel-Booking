"""Cancellation classifiers (xgboost_balanced, random_forest, logreg, mlp, knn, linear_svm).

Uses the team's 85/15 GroupShuffleSplit on data/raw/H2.csv and only GUI booking-time columns.
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hotel_ml.config import get_outputs_dir, resolve_path
from hotel_ml.data import APPROVED_INPUT_COLUMNS
from hotel_ml.evaluation import evaluate_classification, write_json
from hotel_ml.registry import get_artifact_path, get_model

NUM_COLS = ["LeadTime", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth", "StaysInWeekendNights",
            "StaysInWeekNights", "Adults", "Children", "Babies"]
CAT_COLS = ["ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel",
            "ReservedRoomType", "CustomerType"]


def make_pipeline(model):
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    return Pipeline([("prep", prep), ("ss", StandardScaler()), ("model", model)])


def load_classification_split(random_state=42):
    df = pd.read_csv(resolve_path("data/raw/H2.csv"))
    for col in ("Meal", "ReservedRoomType", "AssignedRoomType", "DepositType", "Agent", "Company"):
        if pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].str.strip()

    df["Agent"] = df["Agent"].replace("NULL", np.nan).fillna("No Agent").astype(str)
    df["Company"] = df["Company"].replace("NULL", np.nan).fillna("No Company").astype(str)
    df = df.dropna(subset=["Children"])
    df["Country"] = df["Country"].fillna("unknown")

    dup_id = df.groupby(list(df.columns), dropna=False).ngroup()
    split = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=random_state)
    train_rows, test_rows = next(split.split(df, groups=dup_id))
    train_rows = np.random.default_rng(random_state).permutation(train_rows)

    all_rows = df.copy()
    all_rows["HasCompany"] = (all_rows["Company"] != "No Company").astype(int)
    date_str = (
        all_rows["ArrivalDateYear"].astype(str)
        + "-"
        + all_rows["ArrivalDateMonth"].astype(str)
        + "-"
        + all_rows["ArrivalDateDayOfMonth"].astype(str)
    )
    all_rows["ArrivalDate"] = pd.to_datetime(date_str, format="%Y-%B-%d")
    all_rows["Agent"] = all_rows["Agent"].replace("No Agent", "no agent")

    approved_cols = list(APPROVED_INPUT_COLUMNS)
    train_part = all_rows.iloc[train_rows]
    test_part = all_rows.iloc[test_rows]
    return (
        train_part[approved_cols].copy(),
        train_part["IsCanceled"].astype(int).copy(),
        test_part[approved_cols].copy(),
        test_part["IsCanceled"].astype(int).copy(),
    )


def train_and_save(model_id, pipe, split_data=None):
    if split_data is None:
        split_data = load_classification_split()
    X_train, y_train, X_test, y_test = split_data
    pipe.fit(X_train, y_train)

    prob = pipe.predict_proba(X_test)[:, 1]
    metrics = evaluate_classification(y_test, (prob >= 0.5).astype(int), prob)
    metrics["n_train"] = len(X_train)
    metrics["n_test"] = len(X_test)

    art_path = get_artifact_path(get_model("classification", model_id))
    art_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, art_path, compress=3)

    metrics_path = get_outputs_dir("classification") / "model_metrics.json"
    all_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    all_metrics[model_id] = metrics
    write_json(metrics_path, all_metrics)

    print(f"{model_id}: test accuracy {metrics['accuracy']:.4f}, ROC-AUC {metrics['roc_auc']:.4f} -> {art_path}")
    return {"metrics": metrics, "artifact": str(art_path)}


def train_classification_models(model_ids=("xgboost_balanced", "random_forest", "logreg", "mlp", "knn", "linear_svm")):
    from hotel_ml.classification import (
        knn,
        linear_svm,
        logreg,
        mlp,
        random_forest,
        xgboost,
    )

    builders = {
        "xgboost_balanced": xgboost.build_xgboost,
        "random_forest": random_forest.build,
        "logreg": logreg.build,
        "mlp": mlp.build,
        "knn": knn.build_knn,
        "linear_svm": linear_svm.build_linear_svm,
    }
    split_data = load_classification_split()
    results = {}
    for mid in model_ids:
        results[mid] = train_and_save(mid, builders[mid](), split_data=split_data)

    from hotel_ml.classification.figures import save_classification_figures
    save_classification_figures(list(model_ids))
    return results
