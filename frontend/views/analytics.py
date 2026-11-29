"""Dedicated Analytics Dashboard for FreshCheck AI.

Renders dataset statistics, binary freshness distribution, food-wise breakdowns,
train/val/test splits, data cleaning audit findings, and machine learning model metrics.
"""

import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional
import streamlit as st

from frontend.components.charts import (
    create_dataset_freshness_donut,
    create_dataset_splits_chart,
    create_food_distribution_bar_chart,
)
from frontend.config import (
    CATEGORY_METRICS,
    DATASET_CLEANING_AUDIT,
    DATASET_SPLITS,
    SUPPORTED_CATEGORIES,
    TOTAL_CATEGORIES_COUNT,
    TOTAL_DATASET_IMAGES,
    TOTAL_FRESH_IMAGES,
    TOTAL_SPOILED_IMAGES,
)
from frontend.theme import get_current_theme, get_theme_palette


def render_analytics_view(
    on_navigate_analyzer: Optional[Callable[[], None]] = None,
) -> None:
    """Render the dedicated Dataset & Model Analytics page."""
    palette = get_theme_palette()
    active_theme = get_current_theme()

    # Header
    st.markdown(
        """
        <div style="margin-bottom: 1.5rem;">
            <h2 style="font-weight: 800; margin-bottom: 0.2rem; color: var(--fc-text-primary);">
                📊 Curated Dataset & Model Analytics
            </h2>
            <p style="color: var(--fc-text-muted); font-size: 0.95rem; margin-top: 0;">
                Comprehensive analytics for the 19,522-image produce dataset, binary class balances, 
                split distributions, data cleaning audit findings, and model performance.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ========================================================================
    # 1. KPI Cards Row
    # ========================================================================
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    with kpi1:
        st.markdown(
            f"""
            <div class="fc-stat-card" style="border-top: 3px solid #3B82F6;">
                <div class="fc-stat-title">TOTAL DATASET</div>
                <div class="fc-stat-value" style="color: #3B82F6;">{TOTAL_DATASET_IMAGES:,}</div>
                <div class="fc-stat-sub">100% Curated produce images</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi2:
        fresh_pct = round((TOTAL_FRESH_IMAGES / TOTAL_DATASET_IMAGES) * 100, 1)
        st.markdown(
            f"""
            <div class="fc-stat-card" style="border-top: 3px solid #10B981;">
                <div class="fc-stat-title">FRESH PRODUCE</div>
                <div class="fc-stat-value" style="color: #10B981;">{TOTAL_FRESH_IMAGES:,}</div>
                <div class="fc-stat-sub"><strong>{fresh_pct}%</strong> binary proportion</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi3:
        spoiled_pct = round((TOTAL_SPOILED_IMAGES / TOTAL_DATASET_IMAGES) * 100, 1)
        st.markdown(
            f"""
            <div class="fc-stat-card" style="border-top: 3px solid #EF4444;">
                <div class="fc-stat-title">SPOILED PRODUCE</div>
                <div class="fc-stat-value" style="color: #EF4444;">{TOTAL_SPOILED_IMAGES:,}</div>
                <div class="fc-stat-sub"><strong>{spoiled_pct}%</strong> binary proportion</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi4:
        st.markdown(
            f"""
            <div class="fc-stat-card" style="border-top: 3px solid #8B5CF6;">
                <div class="fc-stat-title">PRODUCE CATEGORIES</div>
                <div class="fc-stat-value" style="color: #8B5CF6;">{TOTAL_CATEGORIES_COUNT}</div>
                <div class="fc-stat-sub">Apple, Banana, Cucumber, Orange, Potato, Tomato</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.2rem;'></div>", unsafe_allow_html=True)

    # ========================================================================
    # 2. Charts Row 1: Donut & Dataset Splits
    # ========================================================================
    col_chart_left, col_chart_right = st.columns(2)

    with col_chart_left:
        st.markdown(
            """
            <div class="fc-card" style="padding: 1.2rem 1.4rem;">
                <div style="font-weight: 700; font-size: 1.05rem; margin-bottom: 0.2rem; color: var(--fc-text-primary);">
                    Freshness Class Distribution
                </div>
                <div style="font-size: 0.82rem; color: var(--fc-text-muted); margin-bottom: 0.6rem;">
                    Binary distribution across all 19,522 high-resolution produce images.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        donut_fig = create_dataset_freshness_donut(theme_name=active_theme)
        st.plotly_chart(donut_fig, use_container_width=True, config={"displayModeBar": False})

    with col_chart_right:
        st.markdown(
            """
            <div class="fc-card" style="padding: 1.2rem 1.4rem;">
                <div style="font-weight: 700; font-size: 1.05rem; margin-bottom: 0.2rem; color: var(--fc-text-primary);">
                    Dataset Split Distribution (70 / 15 / 15)
                </div>
                <div style="font-size: 0.82rem; color: var(--fc-text-muted); margin-bottom: 0.6rem;">
                    Training (13,659), Validation (2,924), and Testing (2,939) partition sizes.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        split_fig = create_dataset_splits_chart(theme_name=active_theme)
        st.plotly_chart(split_fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div style='height: 1.2rem;'></div>", unsafe_allow_html=True)

    # ========================================================================
    # 3. Charts Row 2: Food-Wise Grouped Comparison Bar Chart
    # ========================================================================
    st.markdown(
        """
        <div class="fc-card" style="padding: 1.2rem 1.4rem; margin-bottom: 0.5rem;">
            <div style="font-weight: 700; font-size: 1.05rem; margin-bottom: 0.2rem; color: var(--fc-text-primary);">
                Category-Wise Fresh vs. Spoiled Volume
            </div>
            <div style="font-size: 0.82rem; color: var(--fc-text-muted);">
                Detailed comparison across Apple, Banana, Cucumber, Orange, Potato, and Tomato.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    bar_fig = create_food_distribution_bar_chart(theme_name=active_theme)
    st.plotly_chart(bar_fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div style='height: 1.2rem;'></div>", unsafe_allow_html=True)

    # ========================================================================
    # 4. Dataset Cleaning & Data Hygiene Audit
    # ========================================================================
    st.markdown(
        """
        <h4 style="font-weight: 800; margin-bottom: 0.6rem; color: var(--fc-text-primary);">
            🛡️ Dataset Cleaning & Quality Verification Audit
        </h4>
        """,
        unsafe_allow_html=True,
    )

    audit_col1, audit_col2, audit_col3, audit_col4 = st.columns(4)

    with audit_col1:
        st.markdown(
            f"""
            <div class="fc-stat-card" style="border-left: 4px solid #10B981;">
                <div class="fc-stat-title">EXACT DUPLICATES REMOVED</div>
                <div class="fc-stat-value" style="color: #10B981; font-size: 1.6rem;">{DATASET_CLEANING_AUDIT['exact_duplicates_removed']:,}</div>
                <div class="fc-stat-sub">Purged via MD5/SHA256 hash matching</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with audit_col2:
        st.markdown(
            f"""
            <div class="fc-stat-card" style="border-left: 4px solid #3B82F6;">
                <div class="fc-stat-title">CORRUPTED IMAGES</div>
                <div class="fc-stat-value" style="color: #3B82F6; font-size: 1.6rem;">{DATASET_CLEANING_AUDIT['corrupted_images_reported']}</div>
                <div class="fc-stat-sub">0 unreadable or truncated headers</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with audit_col3:
        st.markdown(
            f"""
            <div class="fc-stat-card" style="border-left: 4px solid #F59E0B;">
                <div class="fc-stat-title">LABEL CONFLICTS</div>
                <div class="fc-stat-value" style="color: #F59E0B; font-size: 1.6rem;">{DATASET_CLEANING_AUDIT['contradictory_duplicates_flagged']}</div>
                <div class="fc-stat-sub">0 contradictory class assignments</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with audit_col4:
        st.markdown(
            f"""
            <div class="fc-stat-card" style="border-left: 4px solid #8B5CF6;">
                <div class="fc-stat-title">SPLIT OVERLAP (LEAKAGE)</div>
                <div class="fc-stat-value" style="color: #8B5CF6; font-size: 1.3rem;">0 Overlaps</div>
                <div class="fc-stat-sub">Train/Val/Test strict partitioning</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # ========================================================================
    # 5. Machine Learning Model Performance Section
    # ========================================================================
    st.markdown(
        """
        <h4 style="font-weight: 800; margin-bottom: 0.6rem; color: var(--fc-text-primary);">
            🎯 Model Evaluation & Test Metrics
        </h4>
        """,
        unsafe_allow_html=True,
    )

    metrics_file = Path(__file__).resolve().parent.parent.parent / "models" / "evaluation_metrics.json"
    if metrics_file.exists():
        try:
            with open(metrics_file, "r", encoding="utf-8") as f:
                eval_metrics = json.load(f)

            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            with m_col1:
                acc = eval_metrics.get("test_accuracy", 0.0)
                st.metric("Test Accuracy", f"{acc * 100:.2f}%")
            with m_col2:
                prec = eval_metrics.get("precision", 0.0)
                st.metric("Precision (Weighted)", f"{prec * 100:.2f}%")
            with m_col3:
                rec = eval_metrics.get("recall", 0.0)
                st.metric("Recall (Weighted)", f"{rec * 100:.2f}%")
            with m_col4:
                f1 = eval_metrics.get("f1_score", 0.0)
                st.metric("F1-Score", f"{f1 * 100:.2f}%")

            if "confusion_matrix" in eval_metrics:
                st.markdown("<h5 style='margin-top: 1rem;'>Confusion Matrix (Test Set)</h5>", unsafe_allow_html=True)
                cm_data = eval_metrics["confusion_matrix"]
                st.dataframe(cm_data, use_container_width=True)
        except Exception as exc:
            st.warning(f"Could not parse model evaluation metrics: {exc}")
    else:
        st.markdown(
            """
            <div style="background: rgba(59, 130, 246, 0.08); border: 1px solid rgba(59, 130, 246, 0.3); border-radius: 8px; padding: 1.2rem;">
                <div style="display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.4rem;">
                    <span style="font-size: 1.2rem;">ℹ️</span>
                    <strong style="color: #3B82F6; font-size: 1rem;">Model Evaluation Logging</strong>
                </div>
                <p style="margin: 0; font-size: 0.9rem; color: var(--fc-text-body); line-height: 1.5;">
                    Live test set evaluation metrics (Accuracy, Precision, Recall, F1) are displayed here automatically 
                    when generated by your training evaluation pipeline at <code>models/evaluation_metrics.json</code>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # CTA to Analyzer
    if on_navigate_analyzer:
        c1, c2, _ = st.columns([1.5, 1.5, 2])
        with c1:
            if st.button("🚀 Run Live Food Analysis", type="primary", use_container_width=True):
                on_navigate_analyzer()
                st.rerun()
