import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from hotel_ml.features import BookingFeatureEngineer


class NonNegativeRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, estimator=None, min_value=0.0):
        self.estimator = estimator
        self.min_value = min_value

    def fit(self, X, y, sample_weight=None, **fit_params):
        self.estimator_ = clone(self.estimator)
        if sample_weight is not None:
            fit_params["sample_weight"] = sample_weight
        self.estimator_.fit(X, y, **fit_params)
        return self

    def predict(self, X):
        return np.clip(self.estimator_.predict(X), self.min_value, None)


class ResidualHybridRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, linear_estimator=None, residual_estimator=None, min_value=0.0):
        self.linear_estimator = linear_estimator
        self.residual_estimator = residual_estimator
        self.min_value = min_value

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype=float)
        self.linear_estimator_ = clone(self.linear_estimator).fit(X, y_arr)
        residuals = y_arr - np.asarray(self.linear_estimator_.predict(X), dtype=float)
        self.residual_estimator_ = clone(self.residual_estimator).fit(X, residuals)
        return self

    def predict(self, X):
        lin = np.asarray(self.linear_estimator_.predict(X), dtype=float)
        res = np.asarray(self.residual_estimator_.predict(X), dtype=float)
        return np.clip(lin + res, self.min_value, None)


def _clip_non_negative_log1p(X):
    return np.log1p(np.clip(X, a_min=0.0, a_max=None))


def _cat_pipe(min_freq=5, fill_value="unknown"):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=fill_value)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=min_freq, sparse_output=False)),
    ])


def apply_training_target_cap(X_train, y_train, upper_cap=1000.0):
    if upper_cap is None:
        return X_train, y_train, 0
    keep = y_train <= upper_cap
    dropped = int((~keep).sum())
    if dropped == 0:
        return X_train, y_train, 0
    return X_train.loc[keep].reset_index(drop=True), y_train.loc[keep].reset_index(drop=True), dropped


def build_supervised_preprocessor(
    include_arrival_year=True,
    include_arrival_month=True,
    add_cyclical_calendar=True,
    add_stay_guest_ratios=True,
    scale_numeric=True,
    min_agent_frequency=50,
    min_low_card_frequency=5,
):
    fe = BookingFeatureEngineer(
        include_arrival_year=include_arrival_year,
        add_cyclical_calendar=add_cyclical_calendar,
        add_stay_guest_ratios=add_stay_guest_ratios,
        drop_raw_date=True,
    )
    num_cols, cat_cols = fe.get_output_column_groups()
    low_cats = []
    for c in cat_cols:
        if c == "Agent":
            continue
        if not include_arrival_month and c == "ArrivalDateMonth":
            continue
        low_cats.append(c)

    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    transformers = [
        ("num", Pipeline(num_steps), num_cols),
        ("cat_low", _cat_pipe(min_low_card_frequency, "unknown"), low_cats),
        ("cat_agent", _cat_pipe(min_agent_frequency, "no agent"), ["Agent"]),
    ]
    ct = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)
    return Pipeline([("features", fe), ("transform", ct)])


def make_linear_prep(include_year=True, min_agent_freq=50):
    return build_supervised_preprocessor(
        include_arrival_year=include_year,
        scale_numeric=True,
        min_agent_frequency=min_agent_freq,
    )


def make_tree_prep(include_month=False, add_cyclical=False, add_ratios=False, min_agent_freq=50):
    return build_supervised_preprocessor(
        include_arrival_year=False,
        include_arrival_month=include_month,
        add_cyclical_calendar=add_cyclical,
        add_stay_guest_ratios=add_ratios,
        scale_numeric=False,
        min_agent_frequency=min_agent_freq,
    )


def build_clustering_preprocessor(numerical_cols, categorical_cols, binary_cols=None, log1p_cols=None, use_log1p=True):
    binary_cols = list(binary_cols or [])
    if use_log1p and log1p_cols:
        log_set = set(log1p_cols)
    else:
        log_set = set()

    log_num = []
    plain_num = []
    for c in numerical_cols:
        if c in log_set:
            log_num.append(c)
        else:
            plain_num.append(c)

    transformers = []
    if log_num:
        log_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(_clip_non_negative_log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num_log", log_pipe, log_num))
    if plain_num:
        plain_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num_plain", plain_pipe, plain_num))
    if binary_cols:
        transformers.append(("binary", Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))]), binary_cols))
    if categorical_cols:
        transformers.append(("cat", _cat_pipe(None, "unknown"), list(categorical_cols)))

    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)
