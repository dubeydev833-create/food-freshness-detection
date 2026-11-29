"""Home Dashboard View for FreshCheck AI.

Provides a premium dark-themed overview featuring the actual 19,522 image dataset,
binary freshness breakdown, 6 supported food categories with fresh/spoiled counts,
and the 3-step deep learning evaluation workflow.
"""

from typing import Any, Callable, Dict, List, Optional
import streamlit as st

from frontend.auth_utils import get_current_user, is_authenticated
from frontend.components.charts import create_dataset_freshness_donut
from frontend.config import (
    CATEGORY_METRICS,
    SUPPORTED_CATEGORIES,
    TOTAL_CATEGORIES_COUNT,
    TOTAL_DATASET_IMAGES,
    TOTAL_FRESH_IMAGES,
    TOTAL_SPOILED_IMAGES,
)
from frontend.theme import get_current_theme


def render_dashboard_view(
    history: Optional[List[Dict[str, Any]]] = None,
    on_navigate_analyzer: Optional[Callable[[], None]] = None,
    on_navigate_analytics: Optional[Callable[[], None]] = None,
    on_navigate_history: Optional[Callable[[], None]] = None,
    **kwargs: Any,
) -> None:
    """Render the Home Dashboard with real dataset metrics and category cards."""
    current_user = get_current_user()
    active_theme = get_current_theme()

    # ========================================================================
    # A. Welcome Section
    # ========================================================================
    user_greeting = f", {current_user.get('name')}" if (is_authenticated() and current_user) else ""

    st.markdown(
        f"""
        <div class="fc-card" style="padding: 1.8rem 2rem; border-left: 5px solid #10B981; margin-bottom: 1.5rem; background: var(--fc-bg-surface);">
            <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 1rem;">
                <div style="max-width: 780px;">
                    <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.4rem;">
                        <span style="font-size: 1.8rem;">🥗</span>
                        <h2 style="margin: 0; font-size: 1.7rem; font-weight: 800; color: var(--fc-text-primary);">
                            FreshCheck <span style="background: linear-gradient(135deg, #6366F1 0%, #38BDF8 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">AI</span>
                        </h2>
                    </div>
                    <div style="font-size: 0.95rem; font-weight: 600; color: #10B981; margin-bottom: 0.6rem;">
                        Smart Food Freshness Detection Platform
                    </div>
                    <p style="color: var(--fc-text-muted); font-size: 0.95rem; line-height: 1.6; margin: 0;">
                        Welcome{user_greeting}! FreshCheck AI uses computer vision to evaluate the freshness of fruits and vegetables into binary 
                        classes: <b style="color: #10B981;">FRESH</b> and <b style="color: #EF4444;">SPOILED</b>. 
                        Trained and validated on a curated dataset of <b>19,522 high-resolution produce images</b> across 6 food varieties.
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Action Buttons
    col_btn1, col_btn2, _ = st.columns([1.2, 1.2, 2.6])
    with col_btn1:
        if st.button("🚀 Launch Food Analyzer", use_container_width=True, type="primary"):
            on_navigate_analyzer()
            st.rerun()
    with col_btn2:
        if st.button("📊 View Full Analytics", use_container_width=True, type="secondary"):
            if on_navigate_analytics:
                on_navigate_analytics()
                st.rerun()

    st.markdown("<div style='height: 1.2rem;'></div>", unsafe_allow_html=True)

    # ========================================================================
    # B. Dataset Overview Cards
    # ========================================================================
    st.markdown("<h4 style='font-weight: 800; margin-bottom: 0.8rem; color: var(--fc-text-primary);'>Curated Dataset Overview</h4>", unsafe_allow_html=True)

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)

    with kpi1:
        st.markdown(
            f"""
            <div class="fc-stat-card" style="border-top: 3px solid #3B82F6;">
                <div class="fc-stat-title">TOTAL IMAGES</div>
                <div class="fc-stat-value" style="color: #3B82F6;">{TOTAL_DATASET_IMAGES:,}</div>
                <div class="fc-stat-sub">100% Curated dataset</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi2:
        st.markdown(
            f"""
            <div class="fc-stat-card" style="border-top: 3px solid #10B981;">
                <div class="fc-stat-title">FRESH IMAGES</div>
                <div class="fc-stat-value" style="color: #10B981;">{TOTAL_FRESH_IMAGES:,}</div>
                <div class="fc-stat-sub">45.0% of total images</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi3:
        st.markdown(
            f"""
            <div class="fc-stat-card" style="border-top: 3px solid #EF4444;">
                <div class="fc-stat-title">SPOILED IMAGES</div>
                <div class="fc-stat-value" style="color: #EF4444;">{TOTAL_SPOILED_IMAGES:,}</div>
                <div class="fc-stat-sub">55.0% of total images</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with kpi4:
        st.markdown(
            f"""
            <div class="fc-stat-card" style="border-top: 3px solid #8B5CF6;">
                <div class="fc-stat-title">SUPPORTED CATEGORIES</div>
                <div class="fc-stat-value" style="color: #8B5CF6;">{TOTAL_CATEGORIES_COUNT}</div>
                <div class="fc-stat-sub">Produce varieties</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # ========================================================================
    # C. Freshness Distribution & Quality Cleaning Summary
    # ========================================================================
    col_chart, col_cleaning = st.columns([1.2, 1.0], gap="large")

    with col_chart:
        donut_fig = create_dataset_freshness_donut(theme_name=active_theme)
        st.plotly_chart(donut_fig, use_container_width=True, config={"displayModeBar": False})

    with col_cleaning:
        st.markdown(
            """
            <div class="fc-card" style="height: 100%; padding: 1.4rem;">
                <div style="font-size: 0.82rem; font-weight: 700; text-transform: uppercase; color: #10B981; letter-spacing: 0.05em; margin-bottom: 0.5rem;">
                    Data Integrity & Cleaning Audit
                </div>
                <h4 style="margin-top: 0; color: var(--fc-text-primary); font-size: 1.15rem; font-weight: 700;">
                    Rigorous Benchmark Verification
                </h4>
                <p style="font-size: 0.88rem; color: var(--fc-text-muted); line-height: 1.5;">
                    The dataset has undergone automated perceptual hashing and cross-split verification to eliminate artifacts and prevent data leakage:
                </p>
                <div style="display: flex; flex-direction: column; gap: 0.5rem; margin-top: 0.8rem;">
                    <div style="display: flex; justify-content: space-between; font-size: 0.85rem; padding: 0.4rem 0.6rem; background: var(--fc-bg-subtle); border-radius: 6px;">
                        <span>Exact Duplicates Removed:</span>
                        <strong style="color: #3B82F6;">6,693</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; font-size: 0.85rem; padding: 0.4rem 0.6rem; background: var(--fc-bg-subtle); border-radius: 6px;">
                        <span>Corrupted / Unreadable Images:</span>
                        <strong style="color: #10B981;">0</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; font-size: 0.85rem; padding: 0.4rem 0.6rem; background: var(--fc-bg-subtle); border-radius: 6px;">
                        <span>Contradictory Label Duplicates:</span>
                        <strong style="color: #10B981;">0</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; font-size: 0.85rem; padding: 0.4rem 0.6rem; background: var(--fc-bg-subtle); border-radius: 6px;">
                        <span>Near-Duplicate Overlaps:</span>
                        <strong style="color: #10B981;">0</strong>
                    </div>
                    <div style="display: flex; justify-content: space-between; font-size: 0.85rem; padding: 0.4rem 0.6rem; background: var(--fc-bg-subtle); border-radius: 6px;">
                        <span>Split Overlap / Leakage:</span>
                        <strong style="color: #10B981;">Zero Overlaps</strong>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # ========================================================================
    # D. Supported Food Categories (6 Distinct Produce Cards)
    # ========================================================================
    st.markdown(
        """
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.8rem;">
            <h4 style="font-weight: 800; color: var(--fc-text-primary); margin: 0;">Supported Food Categories (6 Classes)</h4>
            <span style="font-size: 0.82rem; color: var(--fc-text-muted);">Exact image counts from dataset</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_row1_col1, c_row1_col2, c_row1_col3 = st.columns(3)
    c_row2_col1, c_row2_col2, c_row2_col3 = st.columns(3)

    cols = [c_row1_col1, c_row1_col2, c_row1_col3, c_row2_col1, c_row2_col2, c_row2_col3]

    for idx, cat_name in enumerate(SUPPORTED_CATEGORIES):
        data = CATEGORY_METRICS[cat_name]
        with cols[idx]:
            st.markdown(
                f"""
                <div class="fc-card" style="padding: 1.3rem 1.4rem; height: 100%; border-top: 3px solid #10B981;">
                    <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.6rem;">
                        <div style="display: flex; align-items: center; gap: 0.6rem;">
                            <span style="font-size: 2rem;">{data['icon']}</span>
                            <div>
                                <h4 style="margin: 0; font-size: 1.2rem; font-weight: 800; color: var(--fc-text-primary);">{cat_name}</h4>
                                <span style="font-size: 0.75rem; color: #3B82F6; font-weight: 600; text-transform: uppercase;">{data['type']}</span>
                            </div>
                        </div>
                        <div style="text-align: right;">
                            <div style="font-size: 1.15rem; font-weight: 800; color: var(--fc-text-primary);">{data['total']:,}</div>
                            <div style="font-size: 0.72rem; color: var(--fc-text-muted);">Total Images</div>
                        </div>
                    </div>
                    <p style="font-size: 0.82rem; color: var(--fc-text-body); line-height: 1.45; margin-bottom: 0.8rem; min-height: 38px;">
                        {data['description']}
                    </p>
                    <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 0.5rem; padding-top: 0.6rem; border-top: 1px solid var(--fc-border);">
                        <div style="background: rgba(16, 185, 129, 0.08); padding: 0.4rem 0.6rem; border-radius: 6px; border: 1px solid rgba(16, 185, 129, 0.2);">
                            <div style="font-size: 0.7rem; font-weight: 700; color: #10B981;">FRESH</div>
                            <div style="font-size: 0.95rem; font-weight: 800; color: #10B981;">{data['fresh']:,}</div>
                            <div style="font-size: 0.68rem; color: var(--fc-text-muted);">{data['fresh_pct']}%</div>
                        </div>
                        <div style="background: rgba(239, 68, 68, 0.08); padding: 0.4rem 0.6rem; border-radius: 6px; border: 1px solid rgba(239, 68, 68, 0.2);">
                            <div style="font-size: 0.7rem; font-weight: 700; color: #EF4444;">SPOILED</div>
                            <div style="font-size: 0.95rem; font-weight: 800; color: #EF4444;">{data['spoiled']:,}</div>
                            <div style="font-size: 0.68rem; color: var(--fc-text-muted);">{data['spoiled_pct']}%</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1.8rem;'></div>", unsafe_allow_html=True)

    # ========================================================================
    # E. Project Workflow (3 Steps)
    # ========================================================================
    st.markdown("<h4 style='font-weight: 800; margin-bottom: 0.8rem; color: var(--fc-text-primary);'>Project Evaluation Workflow</h4>", unsafe_allow_html=True)
    step1, step2, step3 = st.columns(3)

    with step1:
        st.markdown(
            """
            <div class="fc-card" style="padding: 1.4rem; height: 100%; border-top: 3px solid #3B82F6;">
                <div style="font-size: 2.2rem; margin-bottom: 0.5rem;">📸</div>
                <div style="font-size: 0.78rem; font-weight: 800; color: #3B82F6; text-transform: uppercase;">STEP 1</div>
                <h4 style="margin: 0.2rem 0 0.5rem 0; font-size: 1.1rem; color: var(--fc-text-primary);">Upload or Capture Image</h4>
                <p style="font-size: 0.85rem; color: var(--fc-text-muted); line-height: 1.5; margin: 0;">
                    Select one of the 6 supported produce types and upload a JPG/PNG photo or take a live picture using your camera.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with step2:
        st.markdown(
            """
            <div class="fc-card" style="padding: 1.4rem; height: 100%; border-top: 3px solid #8B5CF6;">
                <div style="font-size: 2.2rem; margin-bottom: 0.5rem;">🧠</div>
                <div style="font-size: 0.78rem; font-weight: 800; color: #8B5CF6; text-transform: uppercase;">STEP 2</div>
                <h4 style="margin: 0.2rem 0 0.5rem 0; font-size: 1.1rem; color: var(--fc-text-primary);">AI-Powered Neural Analysis</h4>
                <p style="font-size: 0.85rem; color: var(--fc-text-muted); line-height: 1.5; margin: 0;">
                    The deep learning vision model extracts surface patterns, discoloration, decay lesions, and structural integrity.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with step3:
        st.markdown(
            """
            <div class="fc-card" style="padding: 1.4rem; height: 100%; border-top: 3px solid #10B981;">
                <div style="font-size: 2.2rem; margin-bottom: 0.5rem;">✅</div>
                <div style="font-size: 0.78rem; font-weight: 800; color: #10B981; text-transform: uppercase;">STEP 3</div>
                <h4 style="margin: 0.2rem 0 0.5rem 0; font-size: 1.1rem; color: var(--fc-text-primary);">Fresh vs. Spoiled Verdict</h4>
                <p style="font-size: 0.85rem; color: var(--fc-text-muted); line-height: 1.5; margin: 0;">
                    Receive an immediate binary classification with probability breakdown, confidence rating, and tailored storage advice.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
