from pathlib import Path

import pandas as pd
import streamlit as st

from common import FIGURES_DIR
from hotel_ml.config import resolve_path
from hotel_ml.inference import artifact_status
from hotel_ml.pipeline import run_all

st.caption(
    "Check saved .joblib models and retrain locally. Edit `MODEL_REGISTRY` in "
    "`src/hotel_ml/registry.py` to add, remove, or swap a champion."
)

records = artifact_status()
project_root = resolve_path(".")

ready_count = 0
total_mb = 0.0
for r in records:
    if r["exists"]:
        ready_count += 1
        total_mb += float(r.get("size_mb", 0.0))

if FIGURES_DIR.exists():
    figure_count = len(list(FIGURES_DIR.glob("*.png")))
else:
    figure_count = 0

if ready_count == len(records):
    ready_delta = "All registered models built"
else:
    ready_delta = "Rebuild missing models"

with st.grid(3):
    st.metric(
        "Models ready",
        f"{ready_count} / {len(records)}",
        delta=ready_delta,
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Total artifact size",
        f"{total_mb:.2f} MB",
        delta="Compressed .joblib bundles",
        delta_color="off",
        border=True,
        height="stretch",
    )
    st.metric(
        "Generated figures",
        f"{figure_count}",
        delta="Saved under reports/figures",
        delta_color="off",
        border=True,
        height="stretch",
    )

rows = []
for r in records:
    raw_path = Path(r["path"])
    try:
        rel_path = raw_path.relative_to(project_root).as_posix()
    except ValueError:
        rel_path = raw_path.name
    rows.append({
        "display_name": r["display_name"],
        "task": r["task"].capitalize(),
        "model_family": r["model_family"],
        "is_champion": bool(r["is_champion"]),
        "exists": bool(r["exists"]),
        "rel_path": rel_path,
        "size_mb": float(r["size_mb"]),
        "updated_at": r["updated_at"],
    })

with st.container(border=True):
    st.subheader("Registered artifact inventory", icon=":material/layers:")
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        alt="Inventory of registered models with champion status, readiness, file sizes, and timestamps",
        column_config={
            "display_name": st.column_config.TextColumn("Model", width="medium", pinned=True),
            "task": "Task",
            "model_family": "Family",
            "is_champion": st.column_config.CheckboxColumn("Champion", disabled=True),
            "exists": st.column_config.CheckboxColumn("Ready", disabled=True),
            "rel_path": st.column_config.TextColumn("Artifact path", width="medium"),
            "size_mb": st.column_config.NumberColumn("Size", format="%.2f MB"),
            "updated_at": "Last updated",
        },
    )

with st.container(border=True):
    st.subheader("Train models locally", icon=":material/play_arrow:")
    st.caption("Fit selected models on the unified splits (85/15 GroupShuffleSplit for supervised, final_train for clustering) and refresh caches.")

    spec_map = {}
    default_selected = []
    for r in records:
        k = f"{r['task']}:{r['model_id']}"
        spec_map[k] = r
        if r["is_champion"]:
            default_selected.append(k)

    def _format_train_key(k):
        return f"{spec_map[k]['task'].capitalize()} · {spec_map[k]['display_name']}"

    train_keys = st.multiselect(
        "Models to train",
        list(spec_map.keys()),
        default=default_selected,
        format_func=_format_train_key,
        key="train_model_multiselect",
    )

    run_mode = None
    with st.container(horizontal=True):
        if st.button("Train selected", icon=":material/play_arrow:", key="train_sel_btn"):
            run_mode = "selected"
        if st.button("Train champions", icon=":material/verified:", key="train_champ_btn"):
            run_mode = "champions"
        if st.button("Train all registered models", type="primary", icon=":material/refresh:", key="train_all_btn"):
            run_mode = "all"

if run_mode == "selected" and not train_keys:
    st.warning("Pick at least one model to train.", icon=":material/warning:")
elif run_mode is not None:
    if run_mode == "selected":
        task_map = {}
        for k in train_keys:
            t_name, m_id = k.split(":", 1)
            task_map.setdefault(t_name, []).append(m_id)
        with st.spinner("Training selected models..."):
            summary = run_all(tuple(task_map.keys()), models=task_map)
    else:
        with st.spinner(f"Training {run_mode} models across all tasks..."):
            summary = run_all(("regression", "classification", "clustering"), models=run_mode)

    st.cache_resource.clear()
    st.cache_data.clear()
    st.success("Training finished and Streamlit caches cleared.", icon=":material/check_circle:")
    st.json(summary)
