"""Home Dashboard View for FreshCheck AI.

Provides SaaS-style overview with personalized greetings, real inventory metrics,
category inspection cards, visual guides, storage best practices, and recent activity.
"""

from typing import Any, Callable, Dict, List, Optional
import pandas as pd
import streamlit as st

from frontend.auth_utils import get_current_user, is_authenticated
from frontend.components.metrics_cards import render_metrics_row
from frontend.components.modals import render_empty_state
from frontend.config import CATEGORY_ICONS, CLASS_COLORS, CLASS_ICONS


def render_dashboard_view(
    history: List[Dict[str, Any]],
    on_navigate_analyzer: Callable[[], None],
    on_navigate_history: Optional[Callable[[], None]] = None,
) -> None:
    """Render the Home Dashboard with real stats, product guides, and recent scans."""
    current_user = get_current_user()

    # A. Welcome Hero Section
    if is_authenticated() and current_user:
        user_display_name = current_user.get("name", "User")
        welcome_title = f"Welcome back, {user_display_name}! 👋"
        welcome_desc = (
            "Ready to assess food freshness? Upload or photograph any produce, meat, or dairy sample "
            "to receive instant computer vision classifications, probability distributions, and storage advice."
        )
    else:
        welcome_title = "Welcome to FreshCheck AI 👋"
        welcome_desc = (
            "Next-generation food freshness intelligence powered by computer vision. "
            "Evaluate visual spoilage tiers across fruits, vegetables, meat, and dairy products to minimize household and retail waste."
        )

    st.markdown(
        f"""
        <div class="fc-card" style="margin-top: 0.5rem; margin-bottom: 1.5rem; border-left: 5px solid #10B981;">
            <div style="display: flex; align-items: flex-start; justify-content: space-between; gap: 1.5rem; flex-wrap: wrap;">
                <div style="flex: 1; min-width: 280px;">
                    <h2 style="margin-top: 0; color: var(--fc-text-primary); font-weight: 800; font-size: 1.8rem;">
                        {welcome_title}
                    </h2>
                    <p style="color: var(--fc-text-muted); font-size: 1rem; line-height: 1.6; margin-bottom: 0.8rem;">
                        {welcome_desc}
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # B. Quick Actions Row
    col_act1, col_act2, col_act3 = st.columns([1, 1, 1])
    with col_act1:
        if st.button("🚀 Launch Food Analyzer", use_container_width=True, type="primary"):
            on_navigate_analyzer()
            st.rerun()
    with col_act2:
        if st.button("📊 View Full Analytics", use_container_width=True, type="secondary"):
            if on_navigate_history:
                on_navigate_history()
                st.rerun()
    with col_act3:
        show_standards = st.button("📚 Food Quality Standards", use_container_width=True, type="secondary")

    st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)

    # C. Statistics Cards (Sourced from actual backend history)
    st.markdown("<h4 style='font-weight: 800; margin-bottom: 0.8rem;'>Inventory Freshness Overview</h4>", unsafe_allow_html=True)
    render_metrics_row(history)

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # D. Food Category Cards
    st.markdown("<h4 style='font-weight: 800; margin-bottom: 0.8rem;'>Supported Food Categories</h4>", unsafe_allow_html=True)
    cat_col1, cat_col2, cat_col3, cat_col4 = st.columns(4)

    with cat_col1:
        st.markdown(
            """
            <div class="fc-cat-card">
                <div style="font-size: 2rem;">🍎</div>
                <div class="fc-cat-title">Fruits</div>
                <div class="fc-cat-desc">
                    Evaluates peel surface integrity, moisture retention, bruising, fungal mold spots, and ripening stages.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with cat_col2:
        st.markdown(
            """
            <div class="fc-cat-card">
                <div style="font-size: 2rem;">🥦</div>
                <div class="fc-cat-title">Vegetables</div>
                <div class="fc-cat-desc">
                    Monitors leaf turgor, wilting, chlorophyll discoloration, dehydration, and bacterial rot symptoms.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with cat_col3:
        st.markdown(
            """
            <div class="fc-cat-card">
                <div style="font-size: 2rem;">🥩</div>
                <div class="fc-cat-title">Meat Products</div>
                <div class="fc-cat-desc">
                    Analyzes color changes, metmyoglobin browning, surface putrefaction, and cold-chain deviation indicators.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with cat_col4:
        st.markdown(
            """
            <div class="fc-cat-card">
                <div style="font-size: 2rem;">🧀</div>
                <div class="fc-cat-title">Dairy & Cheeses</div>
                <div class="fc-cat-desc">
                    Assesses surface curdling, phase separation, fungal hyphae colony formation, and milk souring signs.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # E. How It Works Section
    st.markdown("<h4 style='font-weight: 800; margin-bottom: 0.8rem;'>How FreshCheck AI Works</h4>", unsafe_allow_html=True)
    step_col1, step_col2, step_col3 = st.columns(3)

    with step_col1:
        st.markdown(
            """
            <div class="fc-step-box">
                <div class="fc-step-num">1</div>
                <div style="font-weight: 700; font-size: 1rem; color: var(--fc-text-primary); margin-bottom: 0.3rem;">
                    Upload or Capture
                </div>
                <div style="font-size: 0.88rem; color: var(--fc-text-muted); line-height: 1.5;">
                    Upload a high-resolution food image or capture a live frame directly using your camera.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with step_col2:
        st.markdown(
            """
            <div class="fc-step-box">
                <div class="fc-step-num">2</div>
                <div style="font-weight: 700; font-size: 1rem; color: var(--fc-text-primary); margin-bottom: 0.3rem;">
                    AI Visual Analysis
                </div>
                <div style="font-size: 0.88rem; color: var(--fc-text-muted); line-height: 1.5;">
                    Computer vision models evaluate surface textures, color shifts, and known spoilage markers.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with step_col3:
        st.markdown(
            """
            <div class="fc-step-box">
                <div class="fc-step-num">3</div>
                <div style="font-weight: 700; font-size: 1rem; color: var(--fc-text-primary); margin-bottom: 0.3rem;">
                    Classification & Advice
                </div>
                <div style="font-size: 0.88rem; color: var(--fc-text-muted); line-height: 1.5;">
                    Receive instant Fresh, Moderate, or Spoiled ratings paired with tailored storage guidelines.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # F. Food Storage & Spoilage Prevention Tips
    with st.expander("💡 Essential Food Storage & Spoilage Prevention Tips", expanded=False):
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown(
                """
                **🌡️ Temperature Danger Zone Management**
                - Bacteria multiply rapidly between 5°C and 60°C (41°F - 140°F).
                - Always store perishable meats and dairy below 4°C (40°F).
                - Cool cooked foods rapidly before placing in refrigeration.
                
                **🌬️ Ethylene Gas Isolation**
                - High ethylene emitters (apples, bananas, avocados) accelerate ripening of nearby produce.
                - Keep leafy greens, cucumbers, and berries separated from ethylene producers.
                """
            )
        with t_col2:
            st.markdown(
                """
                **💧 Humidity & Crisper Drawer Optimization**
                - High humidity: Leafy greens, herbs, and broccoli require sealed crisper vents.
                - Low humidity: Fruits and vegetables prone to rotting require open ventilation.
                
                **🥩 Cold Chain Integrity for Fresh Meat**
                - Store poultry and ground meat on the lowest refrigerator shelf to prevent drip contamination.
                - Cook or freeze fresh poultry within 1-2 days of purchase.
                """
            )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # G. Recent Activity / Scan History
    st.markdown("<h4 style='font-weight: 800; margin-bottom: 0.8rem;'>Recent Evaluation Activity</h4>", unsafe_allow_html=True)

    if not history:
        clicked = render_empty_state(
            title="No Evaluation Records Found",
            description="Your recent scans and freshness classifications will appear here once you analyze your first item.",
            icon="🔬",
            button_label="Analyze Your First Item Now",
        )
        if clicked:
            on_navigate_analyzer()
            st.rerun()
        return

    # Recent items (latest 5)
    recent_items = history[:5]

    for item in recent_items:
        category = item.get("category", "General")
        cat_icon = CATEGORY_ICONS.get(category, "🥗")
        pred_class = item.get("predicted_class", "Unknown")
        confidence = item.get("confidence", 0.0)
        conf_pct = round(confidence * 100 if confidence <= 1.0 else confidence, 1)
        timestamp = item.get("timestamp", "Recent")

        badge_class = f"fc-badge-{pred_class.lower()}" if pred_class in ("Fresh", "Moderate", "Spoiled") else ""
        class_icon = CLASS_ICONS.get(pred_class, "•")

        temp = item.get("temperature_celsius")
        cond = item.get("storage_condition")
        meta_str = []
        if temp is not None:
            meta_str.append(f"{temp}°C")
        if cond:
            meta_str.append(cond)
        meta_display = f" · <em>{' / '.join(meta_str)}</em>" if meta_str else ""

        st.markdown(
            f"""
            <div class="fc-card" style="padding: 0.9rem 1.2rem; margin-bottom: 0.75rem; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.75rem;">
                <div style="display: flex; align-items: center; gap: 0.9rem;">
                    <div style="font-size: 1.8rem; width: 44px; height: 44px; display: flex; align-items: center; justify-content: center; background: var(--fc-bg-subtle); border-radius: 10px; border: 1px solid var(--fc-border);">
                        {cat_icon}
                    </div>
                    <div>
                        <div style="font-weight: 700; color: var(--fc-text-primary); font-size: 1rem;">
                            {category}
                        </div>
                        <div style="font-size: 0.8rem; color: var(--fc-text-muted);">
                            {timestamp}{meta_display}
                        </div>
                    </div>
                </div>
                <div style="display: flex; align-items: center; gap: 1rem;">
                    <div style="text-align: right;">
                        <span class="fc-badge {badge_class}">
                            {class_icon} {pred_class}
                        </span>
                        <div style="font-size: 0.8rem; color: var(--fc-text-muted); margin-top: 2px; font-weight: 500;">
                            {conf_pct}% confidence
                        </div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
