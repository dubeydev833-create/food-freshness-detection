"""History View for FreshCheck AI.

Provides persistent historical scan log explorer powered by SQLite,
individual record deletion, bulk clearing, and filtering by produce category and binary class.
"""

from typing import Any, Callable, Dict, List, Optional
import pandas as pd
import streamlit as st

from frontend.api_client import BackendConnectionError, FreshCheckAPIClient
from frontend.auth_utils import get_auth_token, get_current_user
from frontend.components.metrics_cards import render_metrics_row
from frontend.components.modals import render_empty_state
from frontend.config import CATEGORY_ICONS, CLASS_ICONS, FRESHNESS_CLASSES, SUPPORTED_CATEGORIES
from frontend.database import (
    clear_user_history,
    delete_history_record,
    get_user_history,
)
from frontend.theme import get_current_theme


def render_history_view(
    api_client: FreshCheckAPIClient,
    on_navigate_analyzer: Callable[[], None],
) -> None:
    """Render the Historical Scans & Analysis Records dashboard."""
    st.markdown(
        """
        <div style="margin-bottom: 1.2rem;">
            <h2 style="font-weight: 800; margin-bottom: 0.2rem; color: var(--fc-text-primary);">
                📋 Produce Scan History
            </h2>
            <p style="color: var(--fc-text-muted); font-size: 0.95rem; margin-top: 0;">
                Personalized scan logs, binary evaluations, confidence records, and storage conditions.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    current_user = get_current_user()
    user_id = current_user.get("id", 1) if current_user else 1

    # 1. Fetch records from local SQLite database first
    db_records = get_user_history(user_id=user_id)

    # 2. If SQLite is empty, check backend GET /history
    history: List[Dict[str, Any]] = []
    if db_records:
        history = [
            {
                "id": f"scan_{r['id']:03d}",
                "raw_id": r["id"],
                "timestamp": r["created_at"],
                "category": r["food_category"],
                "predicted_class": r["prediction_result"],
                "confidence": r["confidence"],
                "image_filename": r["image_filename"],
                "storage_condition": r["notes"] or "Standard Storage",
            }
            for r in db_records
        ]
    else:
        try:
            token = get_auth_token()
            api_history = api_client.get_history(token=token)
            if api_history:
                history = api_history
        except Exception:
            history = []

    if not history:
        clicked = render_empty_state(
            title="No Previous Scans Found",
            description="Your analysis history database is currently empty. Run your first produce assessment in the Food Analyzer to log records.",
            icon="📭",
            button_label="Launch Food Analyzer 🚀",
        )
        if clicked:
            on_navigate_analyzer()
            st.rerun()
        return

    # Metrics Row
    render_metrics_row(history)

    st.markdown("<hr style='margin: 1.5rem 0; border: none; border-top: 1px solid var(--fc-border);'/>", unsafe_allow_html=True)

    # Scan Records Explorer
    st.markdown("<h4 style='font-weight: 700; margin-bottom: 0.8rem; color: var(--fc-text-primary);'>Scan Log Explorer</h4>", unsafe_allow_html=True)

    # Filters
    col_f1, col_f2, col_f3 = st.columns([1.2, 1.2, 2])
    with col_f1:
        filter_cat = st.selectbox(
            "Filter Category",
            options=["All Categories"] + list(SUPPORTED_CATEGORIES),
        )
    with col_f2:
        filter_class = st.selectbox(
            "Filter Freshness",
            options=["All Classes"] + list(FRESHNESS_CLASSES),
        )
    with col_f3:
        search_query = st.text_input("Search Scans", placeholder="Search by ID, produce type, or notes...")

    # Filter logic
    filtered = list(history)
    if filter_cat != "All Categories":
        filtered = [item for item in filtered if item.get("category") == filter_cat]
    if filter_class != "All Classes":
        filtered = [item for item in filtered if item.get("predicted_class") == filter_class]
    if search_query.strip():
        q = search_query.strip().lower()
        filtered = [
            item for item in filtered
            if q in str(item.get("id", "")).lower()
            or q in str(item.get("storage_condition", "")).lower()
            or q in str(item.get("category", "")).lower()
        ]

    # Convert to presentation DataFrame
    table_rows = []
    for item in filtered:
        cat = item.get("category", "Produce")
        is_legacy = cat not in SUPPORTED_CATEGORIES
        cat_label = f"{cat} (Legacy)" if is_legacy else cat
        cat_icon = CATEGORY_ICONS.get(cat, "🥗")

        p_class = item.get("predicted_class", "Unknown")
        conf = float(item.get("confidence", 0.0))
        conf_str = f"{conf * 100:.1f}%" if conf <= 1.0 else f"{conf:.1f}%"

        cond = item.get("storage_condition") or "-"

        table_rows.append({
            "Scan ID": item.get("id", "N/A"),
            "Timestamp": item.get("timestamp", "-"),
            "Produce Variety": f"{cat_icon} {cat_label}",
            "Freshness Assessment": f"{CLASS_ICONS.get(p_class, '•')} {p_class}",
            "Confidence": conf_str,
            "Environment / Notes": cond,
        })

    if table_rows:
        df_display = pd.DataFrame(table_rows)
        st.dataframe(df_display, use_container_width=True, hide_index=True)
        st.caption(f"Showing {len(table_rows)} of {len(history)} total evaluations.")
    else:
        st.info("No records matched the selected filter criteria.")

    st.markdown("<div style='height: 1.2rem;'></div>", unsafe_allow_html=True)

    # Database Management Options
    with st.expander("⚙️ Manage Evaluation Records"):
        st.markdown("<p style='color: var(--fc-text-muted); font-size: 0.9rem;'>Delete individual records or clear complete history from the persistent database.</p>", unsafe_allow_html=True)

        col_del_ind, col_clear_all = st.columns(2)

        with col_del_ind:
            st.markdown("##### Delete Single Record")
            record_options = [item.get("id", "N/A") for item in history if "raw_id" in item]
            if record_options:
                selected_del_id = st.selectbox("Select Record to Delete", options=record_options)
                if st.button("🗑️ Delete Selected Record", type="secondary"):
                    # Find raw id
                    raw_id = next((item["raw_id"] for item in history if item.get("id") == selected_del_id), None)
                    if raw_id:
                        delete_history_record(record_id=raw_id, user_id=user_id)
                        st.success(f"Record {selected_del_id} deleted.")
                        st.rerun()
            else:
                st.caption("No deletable SQLite records in current session.")

        with col_clear_all:
            st.markdown("##### Clear All Records")
            confirm_clear = st.checkbox("Confirm permanent deletion of all history records", key="confirm_clear_all")
            if st.button("🚨 Clear Entire History", type="secondary", disabled=not confirm_clear):
                clear_user_history(user_id=user_id)
                try:
                    token = get_auth_token()
                    api_client.clear_history(token=token)
                except Exception:
                    pass
                st.success("✅ All evaluation history cleared successfully!")
                st.rerun()
