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

DECISION_LABELS = {
    "kept_winner": "Winner",
    "winner": "Winner",
    "winner_granular": "Winner (granular)",
    "winner_macro": "Winner (macro)",
    "kept": "Kept",
    "baseline": "Baseline",
    "superseded": "Superseded",
    "diagnostic": "Diagnostic",
    "dr_comparison": "DR check",
    "reverted": "Reverted",
    "reference_only": "Reference",
}


def clean_decision_label(val):
    if pd.isna(val):
        return "-"
    key = str(val).strip()
    return DECISION_LABELS.get(key, key.replace("_", " ").capitalize())


def short_run_label(run_id):
    replacements = [
        ("Run1_Baseline_", "Baseline "),
        ("Run1_Tuned_", "Tuned "),
        ("Run2_Tuned_", "Run2 "),
        ("Run2_", "Run2 "),
        ("Run3_", "Run3 "),
        ("_DropMonth_60dRecency", " (DropMonth 60d)"),
        ("_DropMonth_60d", " (DropMonth 60d)"),
        ("_RawTree_Unweighted", " (RawTree)"),
        ("_SPW1", " (spw=1.0)"),
        ("_Balanced", " (Balanced)"),
        ("_ValThr", " (ValThr)"),
    ]
    label = str(run_id)
    for old, new in replacements:
        label = label.replace(old, new)
    return label.replace("_", " ")


def format_model_option(spec):
    if spec.is_champion:
        return f"{spec.display_name} [Champion]"
    return spec.display_name


def _format_pct(v):
    if pd.notna(v):
        return f"{v:.1%}"
    return "-"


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


def _param_text(model_id):
    path = artifact_path_if_ready("classification", model_id)
    if path is None:
        return "artifact missing"
    step_model = get_cached_model("classification", model_id).named_steps["model"]
    if hasattr(step_model, "estimator"):
        est = step_model.estimator.get_params()
    else:
        est = step_model.get_params()
    parts = []
    for key in CLF_SOURCES[model_id][1]:
        parts.append(f"{key}={est.get(key)}")
    return ", ".join(parts)


def regression_summary():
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
        rows.append({
            "model_id": spec.model_id,
            "model": spec.display_name,
            "family": spec.model_family,
            "status": status,
            "source": "src/hotel_ml/" + src_file,
            "features": feats,
            "mae": m.get("mae"),
            "rmse": m.get("rmse"),
            "r2": m.get("r2"),
            "n_train": m.get("n_train"),
            "n_test": m.get("n_test"),
        })
    return pd.DataFrame(rows)


def artifact_path_if_ready(task, model_id):
    for r in artifact_status(task):
        if r["model_id"] == model_id and r["exists"]:
            return r["path"]
    return None


def classification_summary():
    """One row per model in src/hotel_ml/classification: test metrics from
    outputs/classification/model_metrics.json plus the hyperparameters of the saved pipeline."""
    from hotel_ml.registry import get_model_metrics

    champ_id = get_champion("classification").model_id
    rows = []
    for spec in get_models("classification"):
        m = get_model_metrics("classification", spec.model_id)
        rows.append({
            "model_id": spec.model_id,
            "model": spec.display_name,
            "family": spec.model_family,
            "status": "Champion" if spec.model_id == champ_id else "Trained",
            "source": "src/hotel_ml/" + CLF_SOURCES[spec.model_id][0],
            "preprocessing": CLF_PREP[spec.model_id],
            "hyperparameters": _param_text(spec.model_id),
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


def show_clustering_audit(audit_df, alt):
    disp = audit_df.copy()
    for col in ("mean_max_prob", "share_ge_090"):
        disp[col] = disp[col].map(_format_pct)

    st.dataframe(
        disp,
        hide_index=True,
        alt=alt,
        column_config={
            "model": st.column_config.TextColumn("Model", pinned=True),
            "n_clusters": st.column_config.NumberColumn("k", format="%d"),
            "min_cluster_share": st.column_config.NumberColumn("Min share", format="percent"),
            "silhouette": st.column_config.NumberColumn("Silhouette", format="%.4f"),
            "davies_bouldin": st.column_config.NumberColumn("Davies-Bouldin", format="%.4f"),
            "calinski_harabasz": st.column_config.NumberColumn("Calinski-Harabasz", format="%,.1f"),
            "adr_spread_eur": st.column_config.NumberColumn("ADR spread", format="€%.2f"),
            "cancel_spread_pp": st.column_config.NumberColumn("Cancel spread", format="%.2f pp"),
            "ari_vs_kmeans": st.column_config.NumberColumn("ARI vs KMeans", format="%.4f"),
            "ari_vs_gmm": st.column_config.NumberColumn("ARI vs GMM", format="%.4f"),
            "mean_max_prob": "Mean confidence",
            "share_ge_090": "Share >= 90%",
        },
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
