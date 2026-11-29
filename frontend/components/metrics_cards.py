"""Metric Cards Component for FreshCheck AI.

Renders high-impact KPI summary cards for scan history, strictly adhering
to binary classification (Fresh vs Spoiled).
"""

from typing import Any, Dict, List
import streamlit as st


def render_metrics_row(history: List[Dict[str, Any]]) -> None:
    """Render 4 responsive summary KPI cards from real scan history.

    Args:
        history: List of scan records from backend or SQLite database.
    """
    total = len(history)
    fresh_count = sum(1 for item in history if item.get("predicted_class") == "Fresh" or item.get("prediction_result") == "Fresh")
    spoil_count = sum(1 for item in history if item.get("predicted_class") == "Spoiled" or item.get("prediction_result") == "Spoiled")

    fresh_pct = round((fresh_count / total * 100), 1) if total > 0 else 0.0
    spoil_pct = round((spoil_count / total * 100), 1) if total > 0 else 0.0

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            f"""
            <div class="fc-stat-card fc-card-total" style="border-top: 3px solid #3B82F6;">
                <div class="fc-stat-header">
                    <span class="fc-stat-title">Total Scans</span>
                    <span class="fc-stat-icon">📊</span>
                </div>
                <div class="fc-stat-val" style="color: #3B82F6;">{total}</div>
                <div class="fc-stat-sub">Lifetime evaluations logged</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="fc-stat-card fc-card-fresh" style="border-top: 3px solid #10B981;">
                <div class="fc-stat-header">
                    <span class="fc-stat-title">Fresh Items</span>
                    <span class="fc-stat-icon">🟢</span>
                </div>
                <div class="fc-stat-val" style="color: #10B981;">{fresh_count}</div>
                <div class="fc-stat-sub"><strong>{fresh_pct}%</strong> safe for consumption</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="fc-stat-card fc-card-spoiled" style="border-top: 3px solid #EF4444;">
                <div class="fc-stat-header">
                    <span class="fc-stat-title">Spoiled Items</span>
                    <span class="fc-stat-icon">🔴</span>
                </div>
                <div class="fc-stat-val" style="color: #EF4444;">{spoil_count}</div>
                <div class="fc-stat-sub"><strong>{spoil_pct}%</strong> discarded safely</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
            <div class="fc-stat-card" style="border-top: 3px solid #8B5CF6;">
                <div class="fc-stat-header">
                    <span class="fc-stat-title">Produce Quality Index</span>
                    <span class="fc-stat-icon">🥗</span>
                </div>
                <div class="fc-stat-val" style="color: #8B5CF6;">{fresh_pct}%</div>
                <div class="fc-stat-sub">Batch freshness ratio</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
