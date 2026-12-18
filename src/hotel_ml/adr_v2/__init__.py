"""ADR predictor 2: the regression models from the notebooks in notebooks/regression/
(Linear_regression, Random forest, XGBrgressor), kept exactly as in the notebooks:

- data: data/processed/H2.csv (NOT the team's time split / final_train)
- cleaning: drop missing Children, IQR outlier filter on ADR and LeadTime
  per (AssignedRoomType, Groups), top-15 countries
- split: GroupShuffleSplit, 15% test, random_state=42 (identical rows stay together)
- features: one-hot with drop_first, like build() in the notebooks
- models are fit on the notebook's 85% train part and scored on its 15% test part
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

RANDOM_STATE = 42

# src/hotel_ml/adr_v2/__init__.py -> parents[3] is the project root
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "H2.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "adr_v2"
OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "adr_v2"

MODELS = {
    "linear": "Linear Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}

# feature name in the notebooks -> ("num" or "cat", column in H2.csv)
GROUPS = {
    "LeadTime": ("num", "LeadTime"),
    "Adults": ("num", "Adults"),
    "Children": ("num", "Children"),
    "ArrivalYear": ("num", "ArrivalDateYear"),
    "ArrivalWeekNumber": ("num", "ArrivalDateWeekNumber"),
    "StaysWeekendNights": ("num", "StaysInWeekendNights"),
    "StaysWeekNights": ("num", "StaysInWeekNights"),
    "ArrivalMonth": ("cat", "ArrivalDateMonth"),
    "ReservedRoomType": ("cat", "ReservedRoomType"),
    "MarketSegment": ("cat", "MarketSegment"),
    "Meal": ("cat", "Meal"),
    "CustomerType": ("cat", "CustomerType"),
    "DepositType": ("cat", "DepositType"),
    "Agent(top15)": ("cat", "Agent"),
}


# ---------- data: same steps as the notebooks ----------
def load_and_clean():
    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["Children"])
    df["Groups"] = df["Adults"] + df["Children"] + df["Babies"]

    keys = ["AssignedRoomType", "Groups"]
    q1_adr = df.groupby(keys)["ADR"].transform(lambda s: s.quantile(0.25))
    q3_adr = df.groupby(keys)["ADR"].transform(lambda s: s.quantile(0.75))
    iqr_adr = q3_adr - q1_adr
    q1_lead = df.groupby(keys)["LeadTime"].transform(lambda s: s.quantile(0.25))
    q3_lead = df.groupby(keys)["LeadTime"].transform(lambda s: s.quantile(0.75))
    iqr_lead = q3_lead - q1_lead
    df = df[
        (df["ADR"] >= q1_adr - 1.5 * iqr_adr)
        & (df["ADR"] <= q3_adr + 1.5 * iqr_adr)
        & (df["LeadTime"] >= q1_lead - 1.5 * iqr_lead)
        & (df["LeadTime"] <= q3_lead + 1.5 * iqr_lead)
    ].copy()

    # id for identical rows, taken before Country is grouped (same as the notebooks)
    dup_id = df.groupby(list(df.columns), dropna=False, observed=True).ngroup()

    top = df["Country"].value_counts().index[:15]
    df["Country"] = df["Country"].where(df["Country"].isin(top), "Other")

    agent = df["Agent"].fillna("NULL").astype(str).str.strip()
    top_agents = agent.value_counts().index[:15]
    df["Agent"] = agent.where(agent.isin(top_agents), "Other")
    return df, dup_id


def split(df, dup_id):
    groups = dup_id.loc[df.index]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_STATE)
    tr_pos, te_pos = next(gss.split(df, groups=groups))
    tr_pos = np.random.default_rng(RANDOM_STATE).permutation(tr_pos)
    return df.index[tr_pos], df.index[te_pos]


def build(df, groups):
    """Same as build() in the notebooks: numbers as float, categories one-hot (drop_first)."""
    parts = []
    for g in groups:
        kind, col = GROUPS[g]
        if kind == "num":
            parts.append(df[col].astype(float))
        else:
            parts.append(pd.get_dummies(df[col], prefix=col, drop_first=True).astype(float))
    return pd.concat(parts, axis=1)


# ---------- a saved model = estimator + the columns it was trained on ----------
class ADRModel:
    """Remembers the training columns, so one booking from the app gets the same columns.

    A category that was dropped by drop_first (or never seen) becomes all zeros,
    which is exactly how the training data encoded it.
    """

    def __init__(self, groups, estimator):
        self.groups = list(groups)
        self.estimator = estimator
        self.columns = None

    def fit(self, X, y):
        self.columns = list(X.columns)
        self.estimator.fit(X, y)
        return self

    def features(self, raw_df):
        parts = []
        for g in self.groups:
            kind, col = GROUPS[g]
            if kind == "num":
                parts.append(raw_df[col].astype(float))
            else:
                parts.append(pd.get_dummies(raw_df[col], prefix=col).astype(float))
        X = pd.concat(parts, axis=1)
        return X.reindex(columns=self.columns, fill_value=0.0)

    def predict(self, raw_df):
        return self.estimator.predict(self.features(raw_df))


# ---------- train + save ----------
def train_and_save(model_id, groups, estimator, data=None):
    if data is None:
        data = load_and_clean()
    df, dup_id = data
    idx_tr, idx_te = split(df, dup_id)

    X = build(df, groups)
    y = df["ADR"]
    model = ADRModel(groups, estimator).fit(X.loc[idx_tr], y.loc[idx_tr])

    pred = model.estimator.predict(X.loc[idx_te])
    y_te = y.loc[idx_te]
    metrics = {
        "test_mae": round(float(mean_absolute_error(y_te, pred)), 4),
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_te, pred))), 4),
        "test_r2": round(float(r2_score(y_te, pred)), 4),
        "n_train": int(len(idx_tr)),
        "n_test": int(len(idx_te)),
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS_DIR / f"{model_id}.joblib")

    path = OUTPUTS_DIR / "model_metrics.json"
    all_metrics = {}
    if path.exists():
        with open(path) as f:
            all_metrics = json.load(f)
    all_metrics[model_id] = metrics
    with open(path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    return model, metrics


def train_all():
    from . import linear, random_forest, xgboost   # imported here to avoid a circular import

    data = load_and_clean()   # load and clean once, reuse for all 3 models
    for mid, module in (("linear", linear), ("random_forest", random_forest), ("xgboost", xgboost)):
        _, metrics = train_and_save(mid, module.FEATURES, module.build(), data)
        print(mid, metrics)
