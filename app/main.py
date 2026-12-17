import streamlit as st

from common import TABLES_DIR, load_json_cached
from hotel_ml.inference import artifact_status

st.set_page_config(page_icon=":material/hotel:", layout="wide")

pages = {
    "Overview": [
        st.Page("views/overview.py", title="Overview and EDA", icon=":material/dashboard:", url_path="overview", default=True),
        st.Page("views/model_comparison.py", title="Model comparison", icon=":material/bar_chart:", url_path="model_comparison"),
        st.Page("views/tuning_inspector.py", title="Tuning inspector", icon=":material/tune:", url_path="tuning_inspector"),
    ],
    "Predictors": [
        st.Page("views/adr_predictor.py", title="ADR predictor", icon=":material/payments:", url_path="adr_predictor"),
        st.Page("views/cancellation_predictor.py", title="Cancellation predictor", icon=":material/event_busy:", url_path="cancellation_predictor"),
        st.Page("views/clustering_explorer.py", title="Clustering explorer", icon=":material/hub:", url_path="clustering_explorer"),
        st.Page("views/adr_predictor_2.py", title="ADR predictor 2", icon=":material/payments:", url_path="adr_predictor_2"),
    ],
    "System": [
        st.Page("views/artifacts_pipeline.py", title="Artifacts and pipeline", icon=":material/model_training:", url_path="artifacts_pipeline"),
        st.Page("views/leakage_audit.py", title="Champions and audit", icon=":material/verified_user:", url_path="leakage_audit"),
    ],
}

current_page = st.navigation(pages, position="sidebar")

with st.sidebar:
    records = artifact_status()
    ready_count = 0
    for r in records:
        if r["exists"]:
            ready_count += 1
    total_count = len(records)

    if total_count > 0 and ready_count == total_count:
        st.badge(f"{ready_count}/{total_count} models ready", icon=":material/check_circle:", color="green")
    else:
        st.badge(f"{ready_count}/{total_count} models ready", icon=":material/warning:", color="orange")

    audit_summary = load_json_cached(str(TABLES_DIR / "data_quality_audit_summary.json")) or {}
    cleaned_rows = audit_summary.get("cleaning_audit", {}).get("cleaned_rows")
    if cleaned_rows is not None:
        rows_text = f"{int(cleaned_rows):,}"
    else:
        rows_text = "n/a"
    st.caption(f"City Hotel (H2) · {rows_text} valid bookings")

st.title(current_page.title, icon=current_page.icon, anchor=False)
current_page.run()
