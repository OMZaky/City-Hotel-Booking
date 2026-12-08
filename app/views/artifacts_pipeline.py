"""Model registry manager, artifact inventory, and selective pipeline runner."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from common import FIGURES_DIR
from hotel_ml.config import resolve_path
from hotel_ml.inference import all_artifact_status
from hotel_ml.pipeline import run_all
from hotel_ml.registry import (
    get_models_for_task,
    load_gui_selection,
    save_gui_selection,
)

TASK_TITLES = {
    "regression": "Regression (ADR)",
    "classification": "Classification (IsCanceled)",
    "clustering": "Clustering (Segments)",
}

st.caption(
    "Choose which models appear across the GUI, promote any model to champion, "
    "inspect saved .joblib bundles, and train selected or all models locally."
)

records = all_artifact_status()
project_root = resolve_path(".")
displayed_records = [r for r in records if r["is_displayed"]]
ready_displayed = sum(1 for r in displayed_records if r["exists"])
ready_total = sum(1 for r in records if r["exists"])
total_mb = sum(float(r.get("size_mb", 0.0)) for r in records if r["exists"])
figure_count = len(list(FIGURES_DIR.glob("*.png"))) if FIGURES_DIR.exists() else 0

with st.grid(3):
    st.metric(
        "Models built on disk",
        f"{ready_total} / {len(records)}",
        delta=f"{ready_displayed} / {len(displayed_records)} displayed ready",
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

selection = load_gui_selection()

with st.container(border=True):
    st.subheader("GUI displayed models and champion settings", icon=":material/tune:")
    st.caption(
        "Changes save to `configs/gui_models.yaml` and immediately update predictors, "
        "comparisons, and champion summaries."
    )

    new_displayed: dict[str, list[str]] = {}
    new_champions: dict[str, str] = {}

    cols = st.columns(3)
    for col, task in zip(cols, ("regression", "classification", "clustering"), strict=True):
        specs = get_models_for_task(task)
        spec_by_id = {s.model_id: s for s in specs}
        all_ids = [s.model_id for s in specs]

        with col.container(border=True, height="stretch"):
            st.markdown(f"**{TASK_TITLES[task]}**")
            picked_ids = st.multiselect(
                "Displayed models",
                all_ids,
                default=selection["displayed_models"][task],
                format_func=lambda mid, m=spec_by_id: m[mid].display_name,
                key=f"cfg_disp_{task}",
            )
            valid_champs = picked_ids if picked_ids else [selection["champions"][task]]
            cur_champ = selection["champions"][task]
            champ_idx = valid_champs.index(cur_champ) if cur_champ in valid_champs else 0
            picked_champ = st.selectbox(
                "Champion model",
                valid_champs,
                index=champ_idx,
                format_func=lambda mid, m=spec_by_id: m[mid].display_name,
                key=f"cfg_champ_{task}",
            )
            new_displayed[task] = valid_champs
            new_champions[task] = picked_champ or valid_champs[0]

    if st.button("Save GUI selection", type="primary", icon=":material/save:", key="save_gui_sel_btn"):
        save_gui_selection({"champions": new_champions, "displayed_models": new_displayed})
        st.cache_resource.clear()
        st.cache_data.clear()
        st.success("Saved GUI model and champion selections.", icon=":material/check_circle:")
        st.rerun()

rows = []
for r in records:
    raw_path = Path(r["path"])
    try:
        rel_path = raw_path.relative_to(project_root).as_posix()
    except ValueError:
        rel_path = raw_path.name
    rows.append(
        {
            "display_name": r["display_name"],
            "task": r["task"].capitalize(),
            "model_family": r["model_family"],
            "is_champion": bool(r["is_champion"]),
            "is_displayed": bool(r["is_displayed"]),
            "exists": bool(r["exists"]),
            "rel_path": rel_path,
            "size_mb": float(r["size_mb"]),
            "updated_at": r["updated_at"],
        }
    )

status_df = pd.DataFrame(rows)

with st.container(border=True):
    st.subheader("Registered artifact inventory", icon=":material/layers:")
    st.dataframe(
        status_df,
        hide_index=True,
        alt="Inventory of all 15 registered models showing champion status, GUI visibility, disk readiness, and file sizes",
        column_config={
            "display_name": st.column_config.TextColumn("Model", width="medium", pinned=True),
            "task": "Task",
            "model_family": "Family",
            "is_champion": st.column_config.CheckboxColumn("Champion", disabled=True),
            "is_displayed": st.column_config.CheckboxColumn("Shown in GUI", disabled=True),
            "exists": st.column_config.CheckboxColumn("Ready", disabled=True),
            "rel_path": st.column_config.TextColumn("Artifact path", width="medium"),
            "size_mb": st.column_config.NumberColumn("Size", format="%.2f MB"),
            "updated_at": "Last updated",
        },
    )

with st.container(border=True):
    st.subheader("Train models locally", icon=":material/play_arrow:")
    st.caption(
        "Fit any selected models strictly on chronological splits, export .joblib files, "
        "record test metrics, and refresh caches."
    )

    spec_map = {f"{r['task']}:{r['model_id']}": r for r in records}
    all_keys = list(spec_map.keys())
    default_selected = [f"{r['task']}:{r['model_id']}" for r in records if r["is_champion"]]
    train_keys = st.multiselect(
        "Models to train",
        all_keys,
        default=default_selected,
        format_func=lambda k: f"{spec_map[k]['task'].capitalize()} · {spec_map[k]['display_name']}",
        key="train_model_multiselect",
    )

    run_mode: str | None = None
    with st.container(horizontal=True):
        if st.button("Train selected", icon=":material/play_arrow:", key="train_sel_btn"):
            run_mode = "selected"
        if st.button("Train champions", icon=":material/verified:", key="train_champ_btn"):
            run_mode = "champions"
        if st.button(
            "Train all registered models",
            type="primary",
            icon=":material/refresh:",
            key="train_all_btn",
        ):
            run_mode = "all"

if run_mode is not None:
    if run_mode == "selected":
        if not train_keys:
            st.warning("Pick at least one model to train.", icon=":material/warning:")
        else:
            task_map: dict[str, list[str]] = {}
            for k in train_keys:
                t_name, m_id = k.split(":", 1)
                task_map.setdefault(t_name, []).append(m_id)
            with st.spinner("Training selected models..."):
                summary = run_all(tuple(task_map.keys()), models=task_map)
            st.cache_resource.clear()
            st.cache_data.clear()
            st.success("Training finished and Streamlit caches cleared.", icon=":material/check_circle:")
            st.json(summary)
    else:
        with st.spinner(f"Training {run_mode} models across all tasks..."):
            summary = run_all(("regression", "classification", "clustering"), models=run_mode)
        st.cache_resource.clear()
        st.cache_data.clear()
        st.success("Training finished and Streamlit caches cleared.", icon=":material/check_circle:")
        st.json(summary)
