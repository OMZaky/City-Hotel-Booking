"""Shared data loaders, booking presets, and UI helpers for Streamlit pages."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from hotel_ml.config import get_figures_dir, get_tables_dir
from hotel_ml.inference import build_booking_row, load_model
from hotel_ml.pipeline import run_all
from hotel_ml.registry import ModelSpec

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

PRESETS: dict[str, dict[str, Any]] = {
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

_FIELD_KEYS = (
    "lead_time",
    "arrival_date",
    "weekend_nights",
    "week_nights",
    "adults",
    "children",
    "babies",
    "meal",
    "market_segment",
    "distribution_channel",
    "room_type",
    "agent",
    "customer_type",
    "has_company",
)

DECISION_LABELS: dict[str, str] = {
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


def clean_decision_label(val: Any) -> str:
    """Convert raw decision log tokens into clean readable status labels."""
    if pd.isna(val):
        return "-"
    key = str(val).strip()
    return DECISION_LABELS.get(key, key.replace("_", " ").capitalize())


def short_run_label(run_id: str) -> str:
    """Make iteration log run IDs compact and readable for chart axes."""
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


def format_model_option(spec: ModelSpec, champion_id: str) -> str:
    """Format a model label for dropdowns, tagging the active champion dynamically."""
    return f"{spec.display_name} [Champion]" if spec.model_id == champion_id else spec.display_name


@st.cache_data
def load_csv_cached(path_str: str) -> pd.DataFrame | None:
    """Read a CSV file if it exists on disk."""
    path = Path(path_str)
    return pd.read_csv(path) if path.exists() else None


@st.cache_data
def load_json_cached(path_str: str) -> dict[str, Any] | None:
    """Read a JSON dictionary if it exists on disk."""
    path = Path(path_str)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_resource
def get_cached_model(key_or_id: str, task: str | None = None) -> Any:
    """Load and cache a trained joblib model artifact."""
    return load_model(key_or_id, task=task)


def render_train_missing_button(task: str, model_id: str, display_name: str, key: str) -> None:
    """Offer a one-click rebuild button when an optional model artifact is missing."""
    st.warning(
        f"Artifact for `{display_name}` is not built on disk yet.",
        icon=":material/warning:",
    )
    if st.button(f"Train {display_name} now", type="primary", icon=":material/play_arrow:", key=key):
        with st.spinner(f"Training {display_name}..."):
            run_all((task,), models={task: [model_id]})
        st.cache_resource.clear()
        st.cache_data.clear()
        st.rerun()


def show_figure(filename: str, caption: str, alt: str) -> None:
    """Display a generated report figure with explicit alt text."""
    path = FIGURES_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption, alt=alt, width="stretch")
    else:
        st.info(
            f"Figure `{path.name}` is not generated yet. Run `python run_pipeline.py` to build charts.",
            icon=":material/info:",
        )


def _apply_preset(key_prefix: str, preset_name: str) -> None:
    """Copy a preset's fields into session state under key_prefix."""
    values = PRESETS[preset_name]
    for field in _FIELD_KEYS:
        st.session_state[f"{key_prefix}_{field}"] = values[field]


def _on_preset_change(key_prefix: str) -> None:
    """Update form widget state when the user picks a different preset."""
    selected = st.session_state.get(f"{key_prefix}_preset")
    if selected in PRESETS:
        _apply_preset(key_prefix, selected)


def booking_input_form(key_prefix: str) -> pd.DataFrame:
    """Render booking-time input controls and return a validated 18-column row."""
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
            lead_time_raw = st.number_input(
                "Lead time (days)",
                min_value=0,
                max_value=800,
                key=f"{key_prefix}_lead_time",
            )
            arrival_date_raw = st.date_input(
                "Arrival date",
                key=f"{key_prefix}_arrival_date",
            )
            weekend_nights_raw = st.number_input(
                "Weekend nights",
                min_value=0,
                max_value=30,
                key=f"{key_prefix}_weekend_nights",
            )
            week_nights_raw = st.number_input(
                "Week nights",
                min_value=0,
                max_value=60,
                key=f"{key_prefix}_week_nights",
            )
            adults_raw = st.number_input(
                "Adults",
                min_value=1,
                max_value=10,
                key=f"{key_prefix}_adults",
            )
            children_raw = st.number_input(
                "Children",
                min_value=0,
                max_value=10,
                key=f"{key_prefix}_children",
            )
            babies_raw = st.number_input(
                "Babies",
                min_value=0,
                max_value=10,
                key=f"{key_prefix}_babies",
            )

        with col2:
            meal_raw = st.selectbox(
                "Meal plan",
                MEAL_OPTIONS,
                key=f"{key_prefix}_meal",
            )
            segment_raw = st.selectbox(
                "Market segment",
                SEGMENT_OPTIONS,
                key=f"{key_prefix}_market_segment",
            )
            channel_raw = st.selectbox(
                "Distribution channel",
                CHANNEL_OPTIONS,
                key=f"{key_prefix}_distribution_channel",
            )
            room_raw = st.selectbox(
                "Reserved room type",
                ROOM_OPTIONS,
                key=f"{key_prefix}_room_type",
            )
            agent_raw = st.text_input(
                "Agent ID (or 'no agent')",
                key=f"{key_prefix}_agent",
            )
            customer_raw = st.selectbox(
                "Customer type",
                CUSTOMER_OPTIONS,
                key=f"{key_prefix}_customer_type",
            )
            st.space("small")
            has_company = st.toggle(
                "Company booking",
                key=f"{key_prefix}_has_company",
            )

        fallback = PRESETS[default_preset]
        lead_time = int(lead_time_raw) if lead_time_raw is not None else int(fallback["lead_time"])
        if isinstance(arrival_date_raw, dt.datetime):
            arrival_date = arrival_date_raw.date()
        elif isinstance(arrival_date_raw, dt.date):
            arrival_date = arrival_date_raw
        else:
            arrival_date = fallback["arrival_date"]
        weekend_nights = (
            int(weekend_nights_raw) if weekend_nights_raw is not None else int(fallback["weekend_nights"])
        )
        week_nights = int(week_nights_raw) if week_nights_raw is not None else int(fallback["week_nights"])
        adults = int(adults_raw) if adults_raw is not None else int(fallback["adults"])
        children = float(children_raw) if children_raw is not None else float(fallback["children"])
        babies = int(babies_raw) if babies_raw is not None else int(fallback["babies"])
        meal = str(meal_raw) if meal_raw is not None else str(fallback["meal"])
        market_segment = str(segment_raw) if segment_raw is not None else str(fallback["market_segment"])
        distribution_channel = (
            str(channel_raw) if channel_raw is not None else str(fallback["distribution_channel"])
        )
        room_type = str(room_raw) if room_raw is not None else str(fallback["room_type"])
        agent = agent_raw if agent_raw is not None else str(fallback["agent"])
        customer_type = str(customer_raw) if customer_raw is not None else str(fallback["customer_type"])

        total_nights = weekend_nights + week_nights
        if total_nights < 1:
            st.warning(
                "Total reserved nights must be at least 1; adjusted week nights to 1.",
                icon=":material/warning:",
            )
            week_nights = 1

    return build_booking_row(
        lead_time=lead_time,
        arrival_date=arrival_date,
        stays_in_weekend_nights=weekend_nights,
        stays_in_week_nights=week_nights,
        adults=adults,
        children=children,
        babies=babies,
        meal=meal,
        market_segment=market_segment,
        distribution_channel=distribution_channel,
        reserved_room_type=room_type,
        agent=agent,
        customer_type=customer_type,
        has_company=int(bool(has_company)),
    )
