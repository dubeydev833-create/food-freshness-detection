"""Empty States and Notice Components for FreshCheck AI."""

import streamlit as st

from frontend.config import FOOD_SAFETY_DISCLAIMER


def render_empty_state(
    title: str = "No Scan History Found",
    description: str = "Start by uploading an image in the Food Analyzer to receive your first freshness assessment.",
    icon: str = "🥗",
    button_label: str = "Go to Analyzer 🚀",
) -> bool:
    """Render a clean, modern empty state box.

    Returns:
        bool: True if the user clicked the action button.
    """
    st.markdown(
        f"""
        <div class="fc-empty-state">
            <span class="fc-empty-icon">{icon}</span>
            <div class="fc-empty-title">{title}</div>
            <div class="fc-empty-desc">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        return st.button(button_label, use_container_width=True, key="empty_state_btn")


def render_safety_disclaimer() -> None:
    """Render the prominent, legally and academically sound food safety disclaimer."""
    st.markdown(
        f"""
        <div class="fc-disclaimer-card">
            {FOOD_SAFETY_DISCLAIMER}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_backend_offline_alert(backend_url: str = "") -> None:
    """Render user-friendly notification when analysis service is unreachable."""
    st.markdown(
        """
        <div style="background: #FEF2F2; border: 1px solid #FECACA; border-left: 5px solid #EF4444; border-radius: 12px; padding: 1.2rem 1.4rem; margin: 1.2rem 0;">
            <h4 style="color: #991B1B; margin: 0 0 0.5rem 0;">⚠️ Service Temporarily Unavailable</h4>
            <p style="color: #7F1D1D; font-size: 0.9rem; margin-bottom: 0;">
                The food freshness assessment service is currently unreachable. Please check your connection and try again shortly.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
