"""History and Analytics View for FreshCheck AI."""

from typing import Any, Callable, Dict, List

import pandas as pd
import streamlit as st

from frontend.api_client import BackendConnectionError, FreshCheckAPIClient
from frontend.components.charts import (
    create_category_distribution_chart,
    create_freshness_donut_chart,
    create_timeline_chart,
)
from frontend.components.metrics_cards import render_metrics_row
from frontend.components.modals import render_empty_state
from frontend.config import (
    CATEGORY_ICONS,
    CLASS_ICONS,
    FRESHNESS_CLASSES,
    SUPPORTED_CATEGORIES,
)


def _format_confidence(value: Any) -> str:
    """Format confidence supplied as either a fraction or percentage."""
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return "-"

    if not pd.notna(confidence):
        return "-"

    if confidence <= 1.0:
        confidence *= 100.0

    confidence = max(0.0, min(confidence, 100.0))
    return f"{confidence:.1f}%"


def _format_duration(
    days: Any,
    hours: Any,
    formatted_duration: Any = None,
) -> str:
    """Display numeric duration or the backend's formatted duration."""
    parts = []

    if days is not None:
        parts.append(f"{days} d")

    if hours is not None:
        parts.append(f"{hours} h")

    if parts:
        return " ".join(parts)

    if formatted_duration is not None and str(formatted_duration).strip():
        return str(formatted_duration).strip()

    return "-"


def render_history_view(
    api_client: FreshCheckAPIClient,
    on_navigate_analyzer: Callable[[], None],
) -> None:
    """Render the historical scans and analytics dashboard."""

    st.markdown(
        """
        <div style="margin-bottom: 1.2rem;">
            <h2 style="color: #0F172A; font-weight: 800; margin-bottom: 0.2rem;">
                📊 Scan History & Analytics
            </h2>
            <p style="color: #64748B; font-size: 0.95rem; margin-top: 0;">
                Review historical food evaluations, category breakdowns,
                and freshness trends retrieved from the backend database.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Fetch history from the backend.
    try:
        with st.spinner("Fetching historical scans from backend..."):
            raw_history = api_client.get_history()

    except BackendConnectionError:
        st.error(
            f"Could not connect to backend at {api_client.base_url} "
            "to fetch history."
        )
        raw_history = []

    except Exception as exc:
        st.error(f"Failed to load history: {exc}")
        raw_history = []

    # Ignore malformed records instead of allowing them to crash the view.
    if isinstance(raw_history, list):
        history = [
            item for item in raw_history
            if isinstance(item, dict)
        ]
    else:
        history = []

    if not history:
        clicked = render_empty_state(
            title="No Previous Scans Found",
            description=(
                "No valid scan records are currently available. "
                "Run your first analysis in the analyzer to build "
                "historical trends."
            ),
            icon="📭",
            button_label="Start Food Analysis Now 🚀",
        )

        if clicked:
            on_navigate_analyzer()
            st.rerun()

        return

    # Summary metrics.
    render_metrics_row(history)

    st.markdown(
        "<div style='height: 1.5rem;'></div>",
        unsafe_allow_html=True,
    )

    # Analytics visualizations.
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        category_fig = create_category_distribution_chart(history)
        st.plotly_chart(
            category_fig,
            use_container_width=True,
            config={"displayModeBar": False},
        )

    with col_chart2:
        freshness_fig = create_freshness_donut_chart(history)
        st.plotly_chart(
            freshness_fig,
            use_container_width=True,
            config={"displayModeBar": False},
        )

    timeline_fig = create_timeline_chart(history)
    st.plotly_chart(
        timeline_fig,
        use_container_width=True,
        config={"displayModeBar": False},
    )

    st.markdown(
        "<hr style='margin: 1.5rem 0; border: none; "
        "border-top: 1px solid #E2E8F0;'/>",
        unsafe_allow_html=True,
    )

    # Scan records explorer.
    st.markdown(
        "<h4 style='color: #0F172A; font-weight: 700; "
        "margin-bottom: 0.8rem;'>Scan Log Explorer</h4>",
        unsafe_allow_html=True,
    )

    col_f1, col_f2, col_f3 = st.columns([1, 1, 2])

    with col_f1:
        filter_category = st.selectbox(
            "Filter Category",
            options=["All Categories"] + list(SUPPORTED_CATEGORIES),
        )

    with col_f2:
        filter_class = st.selectbox(
            "Filter Freshness",
            options=["All Classes"] + list(FRESHNESS_CLASSES),
        )

    with col_f3:
        search_query = st.text_input(
            "Search (ID or condition)",
            placeholder="e.g. Refrigerated, scan_001...",
        )

    # Apply filters.
    filtered = list(history)

    if filter_category != "All Categories":
        filtered = [
            item for item in filtered
            if item.get("category") == filter_category
        ]

    if filter_class != "All Classes":
        filtered = [
            item for item in filtered
            if item.get("predicted_class") == filter_class
        ]

    if search_query.strip():
        query = search_query.strip().lower()

        filtered = [
            item for item in filtered
            if query in str(item.get("id", "")).lower()
            or query in str(item.get("storage_condition", "")).lower()
            or query in str(item.get("category", "")).lower()
        ]

    # Prepare safe, consistently formatted table values.
    table_rows = []

    for item in filtered:
        category = item.get("category") or "General"
        predicted_class = item.get("predicted_class") or "Unknown"

        temperature = item.get("temperature_celsius")
        temperature_text = (
            f"{temperature} °C"
            if temperature is not None
            else "-"
        )

        table_rows.append(
            {
                "Scan ID": item.get("id", "N/A"),
                "Timestamp": item.get("timestamp", "-"),
                "Category": (
                    f"{CATEGORY_ICONS.get(category, '🥗')} {category}"
                ),
                "Class": (
                    f"{CLASS_ICONS.get(predicted_class, '•')} "
                    f"{predicted_class}"
                ),
                "Confidence": _format_confidence(
                    item.get("confidence")
                ),
                "Temp": temperature_text,
                "Storage Condition": (
                    item.get("storage_condition") or "-"
                ),
                "Duration": _format_duration(
                    item.get("storage_duration_days"),
                    item.get("storage_duration_hours"),
                    item.get("storage_duration"),
                ),
            }
        )

    if table_rows:
        display_df = pd.DataFrame(table_rows)

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            f"Showing {len(table_rows)} of {len(history)} total records."
        )
    else:
        st.info("No records matched the selected filter criteria.")

    st.markdown(
        "<div style='height: 1.5rem;'></div>",
        unsafe_allow_html=True,
    )

    # Clear history only after explicit confirmation.
    with st.expander("⚙️ Manage Scan Database"):
        st.markdown(
            "<p style='color: #64748B; font-size: 0.9rem;'>"
            "Permanently clear scan history from backend records."
            "</p>",
            unsafe_allow_html=True,
        )

        confirm_clear = st.checkbox(
            "Yes, I want to clear all history records from the backend.",
            key="confirm_clear_chk",
        )

        if st.button(
            "🗑️ Clear History Database",
            type="secondary",
            disabled=not confirm_clear,
        ):
            try:
                api_client.clear_history()
                st.success("History cleared successfully!")
                st.rerun()

            except Exception as exc:
                st.error(f"Failed to clear history: {exc}")
