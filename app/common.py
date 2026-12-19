import datetime as dt
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from hotel_ml.config import get_figures_dir, get_tables_dir
from hotel_ml.inference import artifact_status, build_booking_row, load_model
from hotel_ml.registry import get_champion, get_model, get_models

TABLES_DIR = get_tables_dir()
FIGURES_DIR = get_figures_dir()

MEAL_OPTIONS = ["BB", "HB", "FB", "SC", "Undefined"]
SEGMENT_OPTIONS = [
    "Online TA",
    "Offline TA/TO",
    "Groups",
    "Direct",
    "Corporate",
    "Complementary",
    "Aviation",
    "Undefined",
]
CHANNEL_OPTIONS = ["TA/TO", "Direct", "Corporate", "GDS", "Undefined"]
ROOM_OPTIONS = ["A", "B", "C", "D", "E", "F", "G", "P"]
CUSTOMER_OPTIONS = ["Transient", "Transient-Party", "Contract", "Group"]

PRESETS = {
    "Leisure couple": {
        "lead_time": 65,
        "arrival_date": dt.date(2017, 7, 15),
        "weekend_nights": 2,
        "week_nights": 3,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "room_type": "A",
        "agent": "9",
        "customer_type": "Transient",
        "has_company": False,
    },
    "Corporate stay": {
        "lead_time": 5,
        "arrival_date": dt.date(2017, 6, 14),
        "weekend_nights": 0,
        "week_nights": 2,
        "adults": 1,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "market_segment": "Corporate",
        "distribution_channel": "Corporate",
        "room_type": "A",
        "agent": "no agent",
        "customer_type": "Transient",
        "has_company": True,
    },
    "3-adult group": {
        "lead_time": 75,
        "arrival_date": dt.date(2017, 8, 10),
        "weekend_nights": 1,
        "week_nights": 3,
        "adults": 3,
        "children": 0,
        "babies": 0,
        "meal": "HB",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "room_type": "D",
        "agent": "9",
        "customer_type": "Transient",
        "has_company": False,
    },
    "Advance group": {
        "lead_time": 300,
        "arrival_date": dt.date(2017, 5, 18),
        "weekend_nights": 0,
        "week_nights": 2,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "market_segment": "Groups",
        "distribution_channel": "TA/TO",
        "room_type": "A",
        "agent": "1",
        "customer_type": "Transient-Party",
        "has_company": False,
    },
}

def format_model_option(spec):
    if spec.is_champion:
        return f"{spec.display_name} [Champion]"
    return spec.display_name


@st.cache_data
def load_csv_cached(path_str):
    path = Path(path_str)
    if path.exists():
        return pd.read_csv(path)
    return None


@st.cache_data
def load_json_cached(path_str):
    path = Path(path_str)
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return None


@st.cache_resource
def get_cached_model(task, model_id):
    return load_model(task, model_id)


def select_model(task, label, key):
    specs = get_models(task)
    model_ids = []
    for s in specs:
        model_ids.append(s.model_id)

    champ_id = get_champion(task).model_id
    ready_by_id = {}
    for r in artifact_status(task):
        ready_by_id[r["model_id"]] = r["exists"]

    if champ_id in model_ids:
        default_idx = model_ids.index(champ_id)
    else:
        default_idx = 0

    def _format_id(mid):
        return format_model_option(get_model(task, mid))

    selected_id = st.selectbox(
        label,
        model_ids,
        index=default_idx,
        format_func=_format_id,
        key=key,
    )
    if not isinstance(selected_id, str):
        selected_id = champ_id

    spec = get_model(task, selected_id)
    st.caption(spec.description)

    if not ready_by_id.get(selected_id, False):
        st.warning(
            f"Missing artifact for `{spec.display_name}`. "
            f"Run `python run_pipeline.py --task {task} --models {selected_id}` or open Artifacts and pipeline.",
            icon=":material/warning:",
        )
        return spec, None

    return spec, get_cached_model(task, selected_id)


# Classification models that exist in src/hotel_ml/classification, with the source file of each
# and the hyperparameters worth showing (values are read from the trained pipeline, not typed here).
CLF_SOURCES = {
    "xgboost_balanced": ("classification/xgboost.py", ["n_estimators", "learning_rate", "max_depth", "min_child_weight",
                                                       "colsample_bytree", "reg_lambda", "scale_pos_weight"]),
    "random_forest": ("classification/random_forest.py", ["n_estimators", "max_depth", "max_features"]),
    "logreg": ("classification/logreg.py", ["C", "l1_ratio", "solver", "max_iter"]),
    "mlp": ("classification/mlp.py", ["hidden_layer_sizes", "alpha", "learning_rate_init", "early_stopping"]),
    "knn": ("classification/knn.py", ["n_neighbors", "weights", "metric"]),
    "linear_svm": ("classification/linear_svm.py", ["C", "class_weight", "max_iter"]),
}
CLF_PREP = {
    "xgboost_balanced": "make_pipeline: impute, one-hot 6 categoricals, scale (14 inputs)",
    "random_forest": "make_pipeline: impute, one-hot 6 categoricals, scale (14 inputs)",
    "logreg": "make_pipeline: impute, one-hot 6 categoricals, scale (14 inputs)",
    "mlp": "make_pipeline: impute, one-hot 6 categoricals, scale (14 inputs)",
    "knn": "make_linear_prep: scale numerics, one-hot categoricals, rare agents grouped (no year)",
    "linear_svm": "make_linear_prep: scale numerics, one-hot categoricals, rare agents grouped (no year)",
}

REG_SOURCES = {
    "xgboost": ("regression/xgboost.py", "Team notebook features (10 groups, top-15 Agent)"),
    "hybrid_ridge_xgb": ("regression/hybrid_ridge_xgb.py", "Clean booking-time inputs (Stage 1 Ridge + Stage 2 XGBoost)"),
    "random_forest": ("regression/random_forest.py", "Team notebook features (9 groups, top-15 Agent)"),
    "mlp": ("regression/mlp.py", "Clean booking-time inputs (scaled + cyclical calendar)"),
    "linear": ("regression/linear.py", "Team notebook features (9 groups, includes DepositType)"),
}


def _build_clf_for_params(model_id):
    from hotel_ml.classification import (
        knn,
        linear_svm,
        logreg,
        mlp,
        random_forest,
        xgboost,
    )

    if model_id == "xgboost_balanced":
        return xgboost.build_xgboost()
    if model_id == "random_forest":
        return random_forest.build()
    if model_id == "logreg":
        return logreg.build()
    if model_id == "mlp":
        return mlp.build()
    if model_id == "knn":
        return knn.build_knn()
    if model_id == "linear_svm":
        return linear_svm.build_linear_svm()
    return None


def _param_text(model_id):
    pipe = _build_clf_for_params(model_id)
    if pipe is None:
        return "n/a"
    step_model = pipe.named_steps["model"]
    if hasattr(step_model, "estimator"):
        est = step_model.estimator.get_params()
    else:
        est = step_model.get_params()
    parts = []
    for key in CLF_SOURCES[model_id][1]:
        parts.append(f"{key}={est.get(key)}")
    return ", ".join(parts)


def _reg_param_text(model_id):
    from hotel_ml.regression.train import build_regression_model

    model = build_regression_model(model_id)
    if model_id == "linear":
        est = model.get_params()
        keys = ["fit_intercept", "positive"]
    elif model_id == "random_forest":
        est = model.get_params()
        keys = ["n_estimators", "max_depth", "max_features", "min_samples_leaf"]
    elif model_id == "xgboost":
        est = model.get_params()
        keys = ["n_estimators", "learning_rate", "max_depth", "subsample", "reg_lambda"]
    elif model_id == "mlp":
        est = model.named_steps["model"].estimator.get_params()
        keys = ["hidden_layer_sizes", "alpha", "learning_rate_init", "batch_size", "early_stopping"]
    elif model_id == "hybrid_ridge_xgb":
        ridge_alpha = model.linear_estimator.named_steps["model"].get_params()["alpha"]
        xgb_params = model.residual_estimator.named_steps["model"].get_params()
        parts = [f"ridge_alpha={ridge_alpha}"]
        for key in ["n_estimators", "learning_rate", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda"]:
            parts.append(f"xgb_{key}={xgb_params.get(key)}")
        return ", ".join(parts)
    else:
        return "n/a"

    parts = []
    for key in keys:
        parts.append(f"{key}={est.get(key)}")
    return ", ".join(parts)


def regression_summary(include_params=True):
    from hotel_ml.registry import get_model_metrics

    champ_id = get_champion("regression").model_id
    rows = []
    for spec in get_models("regression"):
        m = get_model_metrics("regression", spec.model_id)
        if spec.model_id == champ_id:
            status = "Champion"
        else:
            status = "Trained"
        src_file, feats = REG_SOURCES.get(spec.model_id, ("regression/train.py", "Booking inputs"))
        if include_params:
            params_text = _reg_param_text(spec.model_id)
        else:
            params_text = ""
        rows.append({
            "model_id": spec.model_id,
            "model": spec.display_name,
            "family": spec.model_family,
            "status": status,
            "source": "src/hotel_ml/" + src_file,
            "features": feats,
            "hyperparameters": params_text,
            "mae": m.get("mae"),
            "rmse": m.get("rmse"),
            "r2": m.get("r2"),
            "n_train": m.get("n_train"),
            "n_test": m.get("n_test"),
        })
    return pd.DataFrame(rows)


def _clust_param_text(model_id):
    from hotel_ml.clustering import gmm, kmeans

    if model_id == "agglomerative":
        return "n_clusters=5, linkage=ward (2,000-row sample)"
    if model_id == "kmeans":
        params = kmeans.build().get_params()
        keys = ["n_clusters", "n_init"]
    elif model_id == "gmm":
        params = gmm.build().get_params()
        keys = ["n_components", "covariance_type", "n_init"]
    else:
        return "n/a"
    parts = []
    for key in keys:
        parts.append(f"{key}={params.get(key)}")
    return ", ".join(parts)


def clustering_summary(include_params=True):
    from hotel_ml.registry import get_model_metrics

    champ_id = get_champion("clustering").model_id
    clust_meta = [
        ("kmeans", "K-Means (k=4)", "KMeans", "src/hotel_ml/clustering/kmeans.py"),
        ("gmm", "Gaussian Mixture (k=6, diag)", "GMM", "src/hotel_ml/clustering/gmm.py"),
    ]
    rows = []
    for mid, name, family, source in clust_meta:
        m = get_model_metrics("clustering", mid)
        if mid == champ_id:
            status = "Champion"
        else:
            status = "Trained"
        if include_params:
            params_text = _clust_param_text(mid)
        else:
            params_text = ""
        rows.append({
            "model_id": mid,
            "model": name,
            "family": family,
            "status": status,
            "source": source,
            "features": "LeadTime, Adults, Children",
            "hyperparameters": params_text,
            "n_clusters": m.get("n_clusters"),
            "silhouette": m.get("silhouette"),
            "davies_bouldin": m.get("davies_bouldin"),
            "calinski_harabasz": m.get("calinski_harabasz"),
            "adr_spread_eur": m.get("adr_spread_eur"),
            "cancel_spread_pp": m.get("cancel_spread_pp"),
            "mean_max_prob": m.get("mean_max_prob"),
        })

    agg_path = get_outputs_dir_path("clustering") / "model_metrics.json"
    agg_metrics = load_json_cached(str(agg_path)) or {}
    if isinstance(agg_metrics.get("agglomerative"), dict):
        am = agg_metrics["agglomerative"]
        if include_params:
            agg_params = _clust_param_text("agglomerative")
        else:
            agg_params = ""
        rows.append({
            "model_id": "agglomerative",
            "model": "Agglomerative (Ward, k=5)",
            "family": "Agglomerative",
            "status": "Reference",
            "source": "src/hotel_ml/clustering/agglomerative.py",
            "features": "LeadTime, Adults, Children",
            "hyperparameters": agg_params,
            "n_clusters": am.get("n_clusters"),
            "silhouette": am.get("silhouette"),
            "davies_bouldin": am.get("davies_bouldin"),
            "calinski_harabasz": am.get("calinski_harabasz"),
            "adr_spread_eur": None,
            "cancel_spread_pp": None,
            "mean_max_prob": None,
        })
    return pd.DataFrame(rows)


def get_outputs_dir_path(task):
    from hotel_ml.config import get_outputs_dir

    return get_outputs_dir(task)


def artifact_path_if_ready(task, model_id):
    for r in artifact_status(task):
        if r["model_id"] == model_id and r["exists"]:
            return r["path"]
    return None


def classification_summary(include_params=True):
    from hotel_ml.registry import get_model_metrics

    champ_id = get_champion("classification").model_id
    rows = []
    for spec in get_models("classification"):
        m = get_model_metrics("classification", spec.model_id)
        if spec.model_id == champ_id:
            status = "Champion"
        else:
            status = "Trained"
        if include_params:
            params_text = _param_text(spec.model_id)
        else:
            params_text = ""
        rows.append({
            "model_id": spec.model_id,
            "model": spec.display_name,
            "family": spec.model_family,
            "status": status,
            "source": "src/hotel_ml/" + CLF_SOURCES[spec.model_id][0],
            "preprocessing": CLF_PREP[spec.model_id],
            "hyperparameters": params_text,
            "accuracy": m.get("accuracy"),
            "balanced_accuracy": m.get("balanced_accuracy"),
            "precision": m.get("precision"),
            "recall": m.get("recall"),
            "f1": m.get("f1"),
            "roc_auc": m.get("roc_auc"),
            "pr_auc": m.get("pr_auc"),
            "tn": m.get("tn"),
            "fp": m.get("fp"),
            "fn": m.get("fn"),
            "tp": m.get("tp"),
        })
    return pd.DataFrame(rows)


CLF_METRIC_COLUMNS = {
    "model": st.column_config.TextColumn("Model", pinned=True),
    "status": "Status",
    "roc_auc": st.column_config.NumberColumn("Test ROC-AUC", format="%.4f"),
    "pr_auc": st.column_config.NumberColumn("Test PR-AUC", format="%.4f"),
    "accuracy": st.column_config.NumberColumn("Accuracy", format="percent"),
    "balanced_accuracy": st.column_config.NumberColumn("Balanced acc", format="percent"),
    "precision": st.column_config.NumberColumn("Precision", format="percent"),
    "recall": st.column_config.NumberColumn("Recall", format="percent"),
    "f1": st.column_config.NumberColumn("F1", format="%.4f"),
}


def bar_chart(
    df,
    x,
    y,
    horizontal=False,
    x_name=None,
    y_name=None,
    x_range=None,
    y_range=None,
    tooltip=None,
    height=250,
    alt="",
):
    if horizontal:
        x_axis = {"type": "value"}
        y_axis = {"type": "category", "axisLabel": {"width": 195, "overflow": "truncate"}}
    else:
        x_axis = {"type": "category", "axisLabel": {"interval": 0}}
        y_axis = {"type": "value"}

    if x_name:
        x_axis["name"] = x_name
    if y_name:
        y_axis["name"] = y_name
    if x_range:
        x_axis["min"], x_axis["max"] = x_range
    if y_range:
        y_axis["min"], y_axis["max"] = y_range

    encode = {"x": x, "y": y}
    if tooltip:
        encode["tooltip"] = tooltip

    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": "3%", "right": "6%", "top": 18, "bottom": 24, "containLabel": True},
            "dataset": {"source": df},
            "xAxis": x_axis,
            "yAxis": y_axis,
            "series": [{"type": "bar", "name": x_name or y_name or y, "encode": encode}],
        },
        height=height,
        alt=alt,
    )


def show_figure(filename, caption, alt):
    path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, alt=alt, width="stretch")
    else:
        st.info(
            f"Figure `{path.name}` is missing from `reports/figures/`.",
            icon=":material/info:",
        )


def _apply_preset(key_prefix, preset_name):
    for field, val in PRESETS[preset_name].items():
        st.session_state[f"{key_prefix}_{field}"] = val


def _on_preset_change(key_prefix):
    selected = st.session_state.get(f"{key_prefix}_preset")
    if selected in PRESETS:
        _apply_preset(key_prefix, selected)


def booking_input_form(key_prefix):
    preset_key = f"{key_prefix}_preset"
    default_preset = "Leisure couple"
    if preset_key not in st.session_state or st.session_state[preset_key] not in PRESETS:
        st.session_state[preset_key] = default_preset
        _apply_preset(key_prefix, default_preset)
    elif f"{key_prefix}_lead_time" not in st.session_state:
        _apply_preset(key_prefix, st.session_state[preset_key])

    with st.container(border=True):
        st.markdown("**Booking details**")
        st.caption("Uses the 18 approved inputs available when a reservation is created.")

        st.segmented_control(
            "Booking preset",
            list(PRESETS.keys()),
            required=True,
            key=preset_key,
            on_change=_on_preset_change,
            args=(key_prefix,),
            width="stretch",
        )

        col1, col2 = st.columns(2)
        with col1:
            lead_time_raw = st.number_input("Lead time (days)", 0, 800, key=f"{key_prefix}_lead_time")
            arrival_raw = st.date_input("Arrival date", key=f"{key_prefix}_arrival_date")
            weekend_raw = st.number_input("Weekend nights", 0, 30, key=f"{key_prefix}_weekend_nights")
            week_raw = st.number_input("Week nights", 0, 60, key=f"{key_prefix}_week_nights")
            adults_raw = st.number_input("Adults", 1, 10, key=f"{key_prefix}_adults")
            children_raw = st.number_input("Children", 0, 10, key=f"{key_prefix}_children")
            babies_raw = st.number_input("Babies", 0, 10, key=f"{key_prefix}_babies")

        with col2:
            meal = st.selectbox("Meal plan", MEAL_OPTIONS, key=f"{key_prefix}_meal")
            segment = st.selectbox("Market segment", SEGMENT_OPTIONS, key=f"{key_prefix}_market_segment")
            channel = st.selectbox("Distribution channel", CHANNEL_OPTIONS, key=f"{key_prefix}_distribution_channel")
            room = st.selectbox("Reserved room type", ROOM_OPTIONS, key=f"{key_prefix}_room_type")
            agent = st.text_input("Agent ID (or 'no agent')", key=f"{key_prefix}_agent")
            customer = st.selectbox("Customer type", CUSTOMER_OPTIONS, key=f"{key_prefix}_customer_type")
            st.space("small")
            has_company = st.toggle("Company booking", key=f"{key_prefix}_has_company")

        if isinstance(arrival_raw, dt.datetime):
            arrival_date = arrival_raw.date()
        elif isinstance(arrival_raw, dt.date):
            arrival_date = arrival_raw
        else:
            arrival_date = PRESETS[default_preset]["arrival_date"]

        weekend_nights = int(weekend_raw or 0)
        week_nights = int(week_raw or 0)
        if weekend_nights + week_nights < 1:
            st.warning(
                "Total reserved nights must be at least 1; adjusted week nights to 1.",
                icon=":material/warning:",
            )
            week_nights = 1

    if agent is None:
        agent_val = "no agent"
    else:
        agent_val = agent

    return build_booking_row(
        lead_time=int(lead_time_raw or 0),
        arrival_date=arrival_date,
        stays_in_weekend_nights=weekend_nights,
        stays_in_week_nights=week_nights,
        adults=int(adults_raw or 1),
        children=float(children_raw or 0),
        babies=int(babies_raw or 0),
        meal=str(meal or "BB"),
        market_segment=str(segment or "Online TA"),
        distribution_channel=str(channel or "TA/TO"),
        reserved_room_type=str(room or "A"),
        agent=agent_val,
        customer_type=str(customer or "Transient"),
        has_company=int(bool(has_company)),
    )
