"""Metric Cards Component for FreshCheck AI."""

from typing import Any, Dict, List

import streamlit as st


def render_metrics_row(history: List[Dict[str, Any]]) -> None:
    """Render four summary KPI cards from prediction history."""

    total = len(history)
    fresh_count = sum(
        1 for item in history
        if item.get("predicted_class") == "Fresh"
    )
    spoil_count = sum(
        1 for item in history
        if item.get("predicted_class") == "Spoiled"
    )

    fresh_pct = round(fresh_count / total * 100, 1) if total else 0.0
    spoil_pct = round(spoil_count / total * 100, 1) if total else 0.0

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            f"""
            <div class="fc-stat-card fc-card-total">
                <div class="fc-stat-header">
                    <span class="fc-stat-title">Total Scans</span>
                    <span class="fc-stat-icon">📊</span>
                </div>
                <div class="fc-stat-val">{total}</div>
                <div class="fc-stat-sub">Total items evaluated</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="fc-stat-card fc-card-fresh">
                <div class="fc-stat-header">
                    <span class="fc-stat-title">Fresh</span>
                    <span class="fc-stat-icon" style="background: #ECFDF5; color: #10B981;">🟢</span>
                </div>
                <div class="fc-stat-val" style="color: #065F46;">{fresh_count}</div>
                <div class="fc-stat-sub">Classified as Fresh</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f"""
            <div class="fc-stat-card fc-card-total">
                <div class="fc-stat-header">
                    <span class="fc-stat-title">Freshness Rate</span>
                    <span class="fc-stat-icon">📈</span>
                </div>
                <div class="fc-stat-val">{fresh_pct}%</div>
                <div class="fc-stat-sub">Fresh-classified scans</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
            <div class="fc-stat-card fc-card-spoiled">
                <div class="fc-stat-header">
                    <span class="fc-stat-title">Spoiled</span>
                    <span class="fc-stat-icon" style="background: #FEF2F2; color: #EF4444;">🔴</span>
                </div>
                <div class="fc-stat-val" style="color: #991B1B;">{spoil_count}</div>
                <div class="fc-stat-sub"><strong>{spoil_pct}%</strong> classified as Spoiled</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
