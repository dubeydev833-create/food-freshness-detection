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
from frontend.config import CATEGORY_ICONS, CLASS_COLORS, CLASS_ICONS, SUPPORTED_CATEGORIES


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
            "Ready to assess produce freshness? Upload or photograph any fruit or vegetable sample "
            "to receive instant computer vision classifications, probability distributions, and storage advice."
        )
    else:
        welcome_title = "Welcome to FreshCheck AI 👋"
        welcome_desc = (
            "Next-generation produce freshness intelligence powered by computer vision. "
            "Evaluate visual spoilage tiers across fruits and vegetables to minimize household and retail waste."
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

    # D. Supported Food Categories Cards (Focused strictly on Fruits and Vegetables)
    st.markdown("<h4 style='font-weight: 800; margin-bottom: 0.8rem;'>Supported Food Categories</h4>", unsafe_allow_html=True)
    cat_col1, cat_col2 = st.columns(2, gap="large")

    with cat_col1:
        st.markdown(
            """
            <div class="fc-cat-card" style="padding: 1.5rem; height: 100%; border-top: 4px solid #10B981;">
                <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 0.75rem;">
                    <span style="font-size: 2.4rem;">🍎</span>
                    <div>
                        <h3 style="margin: 0; font-size: 1.4rem; font-weight: 800; color: var(--fc-text-primary);">Fruits</h3>
                        <span style="font-size: 0.82rem; color: #10B981; font-weight: 600;">Core Produce Classifier</span>
                    </div>
                </div>
                <p style="font-size: 0.92rem; color: var(--fc-text-body); line-height: 1.5; margin-bottom: 1rem;">
                    Analyzes peel surface integrity, epidermal moisture retention, ripening discoloration, bruising, and fungal mold spots.
                </p>
                <div style="font-size: 0.82rem; font-weight: 700; color: var(--fc-text-muted); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.4rem;">Supported Fruit Varieties:</div>
                <div style="display: flex; flex-wrap: wrap; gap: 0.4rem;">
                    <span style="background: var(--fc-bg-subtle, #1E293B); padding: 0.3rem 0.65rem; border-radius: 6px; font-size: 0.82rem; border: 1px solid var(--fc-border); font-weight: 600;">🍎 Apple</span>
                    <span style="background: var(--fc-bg-subtle, #1E293B); padding: 0.3rem 0.65rem; border-radius: 6px; font-size: 0.82rem; border: 1px solid var(--fc-border); font-weight: 600;">🍌 Banana</span>
                    <span style="background: var(--fc-bg-subtle, #1E293B); padding: 0.3rem 0.65rem; border-radius: 6px; font-size: 0.82rem; border: 1px solid var(--fc-border); font-weight: 600;">🥭 Mango</span>
                    <span style="background: var(--fc-bg-subtle, #1E293B); padding: 0.3rem 0.65rem; border-radius: 6px; font-size: 0.82rem; border: 1px solid var(--fc-border); font-weight: 600;">🍊 Orange</span>
                    <span style="background: var(--fc-bg-subtle, #1E293B); padding: 0.3rem 0.65rem; border-radius: 6px; font-size: 0.82rem; border: 1px solid var(--fc-border); font-weight: 600; color: #10B981;">+ Other supported fruits</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with cat_col2:
        st.markdown(
            """
            <div class="fc-cat-card" style="padding: 1.5rem; height: 100%; border-top: 4px solid #059669;">
                <div style="display: flex; align-items: center; gap: 0.8rem; margin-bottom: 0.75rem;">
                    <span style="font-size: 2.4rem;">🥦</span>
                    <div>
                        <h3 style="margin: 0; font-size: 1.4rem; font-weight: 800; color: var(--fc-text-primary);">Vegetables</h3>
                        <span style="font-size: 0.82rem; color: #059669; font-weight: 600;">Core Produce Classifier</span>
                    </div>
                </div>
                <p style="font-size: 0.92rem; color: var(--fc-text-body); line-height: 1.5; margin-bottom: 1rem;">
                    Monitors leaf cellular turgor, wilting progression, chlorophyll degradation, dehydration, and bacterial soft rot symptoms.
                </p>
                <div style="font-size: 0.82rem; font-weight: 700; color: var(--fc-text-muted); text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.4rem;">Supported Vegetable Varieties:</div>
                <div style="display: flex; flex-wrap: wrap; gap: 0.4rem;">
                    <span style="background: var(--fc-bg-subtle, #1E293B); padding: 0.3rem 0.65rem; border-radius: 6px; font-size: 0.82rem; border: 1px solid var(--fc-border); font-weight: 600;">🍅 Tomato</span>
                    <span style="background: var(--fc-bg-subtle, #1E293B); padding: 0.3rem 0.65rem; border-radius: 6px; font-size: 0.82rem; border: 1px solid var(--fc-border); font-weight: 600;">🥔 Potato</span>
                    <span style="background: var(--fc-bg-subtle, #1E293B); padding: 0.3rem 0.65rem; border-radius: 6px; font-size: 0.82rem; border: 1px solid var(--fc-border); font-weight: 600;">🧅 Onion</span>
                    <span style="background: var(--fc-bg-subtle, #1E293B); padding: 0.3rem 0.65rem; border-radius: 6px; font-size: 0.82rem; border: 1px solid var(--fc-border); font-weight: 600;">🥒 Cucumber</span>
                    <span style="background: var(--fc-bg-subtle, #1E293B); padding: 0.3rem 0.65rem; border-radius: 6px; font-size: 0.82rem; border: 1px solid var(--fc-border); font-weight: 600; color: #059669;">+ Other supported vegetables</span>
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

    # F. Produce Storage & Spoilage Prevention Tips
    with st.expander("💡 Essential Produce Storage & Spoilage Prevention Tips", expanded=False):
        t_col1, t_col2 = st.columns(2)
        with t_col1:
            st.markdown(
                """
                **🌬️ Ethylene Gas Isolation**
                - High-ethylene emitters (apples, bananas, mangoes) accelerate the ripening and decay of nearby produce.
                - Keep leafy greens, cucumbers, and sensitive vegetables physically separated from ethylene emitters.
                
                **💧 Humidity & Crisper Drawer Optimization**
                - High humidity: Leafy greens, herbs, carrots, and broccoli thrive with crisper vents closed.
                - Low humidity: Fruits and vegetables prone to decay (apples, citrus, onions) require open airflow.
                """
            )
        with t_col2:
            st.markdown(
                """
                **🌡️ Chilling Injury Prevention**
                - Tropical fruits (bananas, mangoes) and nightshades (tomatoes) suffer chilling injury if stored below 10°C.
                - Store potatoes, onions, and garlic in a cool, dark, dry pantry with good ventilation — never in direct sealed plastic.
                
                **🚿 Post-Harvest Moisture Control**
                - Avoid washing fruits and vegetables until immediately before slicing or consumption.
                - Moisture trapped on produce surfaces accelerates fungal hyphae and mold spore proliferation.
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
        is_legacy = category not in SUPPORTED_CATEGORIES
        cat_display = f"{category} (Legacy)" if is_legacy else category
        cat_icon = CATEGORY_ICONS.get(category, "📦" if is_legacy else "🥗")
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
                            {cat_display}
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
