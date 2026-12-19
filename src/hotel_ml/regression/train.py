import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from hotel_ml.config import get_outputs_dir, resolve_path
from hotel_ml.data import APPROVED_INPUT_COLUMNS
from hotel_ml.evaluation import evaluate_regression, write_json
from hotel_ml.registry import get_artifact_path, get_model, get_models
from hotel_ml.regression.hybrid_ridge_xgb import build_hybrid_ridge_xgb
from hotel_ml.regression.linear import FEATURES as LINEAR_FEATURES
from hotel_ml.regression.linear import build_linear
from hotel_ml.regression.mlp import build_mlp
from hotel_ml.regression.random_forest import FEATURES as RF_FEATURES
from hotel_ml.regression.random_forest import build_random_forest
from hotel_ml.regression.xgboost import FEATURES as XGB_FEATURES
from hotel_ml.regression.xgboost import build_xgboost

RANDOM_STATE = 42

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
    "Agent(top15)": ("cat", "AgentTop15"),
}

TEAM_FEATURES = {
    "linear": LINEAR_FEATURES,
    "random_forest": RF_FEATURES,
    "xgboost": XGB_FEATURES,
}


def load_and_clean():
    df = pd.read_csv(resolve_path("data/processed/H2.csv"))
    df["ArrivalDate"] = pd.to_datetime(df["ArrivalDate"])
    df = df.dropna(subset=["Children"])
    df["Groups"] = df["Adults"] + df["Children"] + df["Babies"]

    keys = ["AssignedRoomType", "Groups"]
    q1_adr = df.groupby(keys)["ADR"].transform(lambda s: s.quantile(0.25))
    q3_adr = df.groupby(keys)["ADR"].transform(lambda s: s.quantile(0.75))
    iqr_adr = q3_adr - q1_adr
    q1_lead = df.groupby(keys)["LeadTime"].transform(lambda s: s.quantile(0.25))
    q3_lead = df.groupby(keys)["LeadTime"].transform(lambda s: s.quantile(0.75))
    iqr_lead = q3_lead - q1_lead

    keep = (
        (df["ADR"] >= q1_adr - 1.5 * iqr_adr)
        & (df["ADR"] <= q3_adr + 1.5 * iqr_adr)
        & (df["LeadTime"] >= q1_lead - 1.5 * iqr_lead)
        & (df["LeadTime"] <= q3_lead + 1.5 * iqr_lead)
    )
    df = df[keep].copy()

    # same group id as the teammates' notebooks before Country/Agent grouping
    dup_id = df.groupby(list(df.columns), dropna=False, observed=True).ngroup()

    top_countries = df["Country"].value_counts().index[:15]
    df["Country"] = df["Country"].where(df["Country"].isin(top_countries), "Other")

    # keep raw Agent intact for mlp and hybrid_ridge_xgb; store capped copy in AgentTop15
    df["Agent"] = df["Agent"].fillna("no agent").astype(str).str.strip()
    agent_for_top = df["Agent"].replace("no agent", "NULL")
    top_agents = list(agent_for_top.value_counts().index[:15])
    df["AgentTop15"] = agent_for_top.where(agent_for_top.isin(top_agents), "Other")
    return df, dup_id, top_agents


def split(df, dup_id):
    groups = dup_id.loc[df.index]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=RANDOM_STATE)
    tr_pos, te_pos = next(gss.split(df, groups=groups))
    tr_pos = np.random.default_rng(RANDOM_STATE).permutation(tr_pos)
    return df.index[tr_pos], df.index[te_pos]


def build_features_matrix(df, groups):
    parts = []
    for g in groups:
        kind, col = GROUPS[g]
        if kind == "num":
            parts.append(df[col].astype(float))
        else:
            parts.append(pd.get_dummies(df[col], prefix=col, drop_first=True).astype(float))
    return pd.concat(parts, axis=1)


class ADRModel:
    def __init__(self, groups, estimator, top_agents=None):
        self.groups = list(groups)
        self.estimator = estimator
        self.top_agents = list(top_agents or [])
        self.columns = None

    def fit(self, X, y):
        self.columns = list(X.columns)
        self.estimator.fit(X, y)
        return self

    def features(self, raw_df):
        frame = raw_df.copy()
        if "DepositType" not in frame.columns:
            frame["DepositType"] = "No Deposit"
        if "AgentTop15" not in frame.columns and "Agent" in frame.columns:
            agent_clean = frame["Agent"].fillna("NULL").astype(str).str.strip()
            agent_clean = agent_clean.replace("no agent", "NULL")
            frame["AgentTop15"] = agent_clean.where(agent_clean.isin(self.top_agents), "Other")

        parts = []
        for g in self.groups:
            kind, col = GROUPS[g]
            if kind == "num":
                parts.append(frame[col].astype(float))
            else:
                parts.append(pd.get_dummies(frame[col], prefix=col).astype(float))
        X = pd.concat(parts, axis=1)
        return X.reindex(columns=self.columns, fill_value=0.0)

    def predict(self, raw_df):
        return self.estimator.predict(self.features(raw_df))


def build_regression_model(model_id):
    if model_id == "linear":
        return build_linear()
    if model_id == "random_forest":
        return build_random_forest()
    if model_id == "xgboost":
        return build_xgboost()
    if model_id == "mlp":
        return build_mlp()
    if model_id == "hybrid_ridge_xgb":
        return build_hybrid_ridge_xgb()
    raise ValueError(f"Unknown regression model: {model_id}")


def train_regression_models(model_ids=None):
    if model_ids is not None:
        selected = list(model_ids)
    else:
        selected = []
        for s in get_models("regression"):
            selected.append(s.model_id)

    df, dup_id, top_agents = load_and_clean()
    idx_tr, idx_te = split(df, dup_id)
    y_tr = df.loc[idx_tr, "ADR"]
    y_te = df.loc[idx_te, "ADR"].to_numpy()

    approved_cols = list(APPROVED_INPUT_COLUMNS)
    x_tr_clean = df.loc[idx_tr, approved_cols].copy()
    x_te_clean = df.loc[idx_te, approved_cols].copy()

    out_dir = get_outputs_dir("regression")
    metrics_path = out_dir / "model_metrics.json"
    all_metrics = {}
    if metrics_path.exists():
        with open(metrics_path) as f:
            all_metrics = json.load(f)

    results = {}
    for mid in selected:
        spec = get_model("regression", mid)
        if mid in TEAM_FEATURES:
            groups = TEAM_FEATURES[mid]
            X = build_features_matrix(df, groups)
            model = ADRModel(groups, build_regression_model(mid), top_agents=top_agents)
            model.fit(X.loc[idx_tr], y_tr)
            preds = model.estimator.predict(X.loc[idx_te])
            to_save = model
        else:
            est = build_regression_model(mid)
            est.fit(x_tr_clean, y_tr)
            preds = est.predict(x_te_clean)
            to_save = est

        metrics = evaluate_regression(y_te, preds)
        metrics["n_train"] = len(idx_tr)
        metrics["n_test"] = len(idx_te)

        art_path = get_artifact_path(spec)
        art_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(to_save, art_path, compress=3)

        all_metrics[mid] = metrics
        results[mid] = {"model": spec.display_name, "metrics": metrics, "artifact": str(art_path)}
        print(f"{mid}: test R2 {metrics['r2']:.4f}, RMSE {metrics['rmse']:.2f}, MAE {metrics['mae']:.2f} -> {art_path}")

    write_json(metrics_path, all_metrics)
    return results
