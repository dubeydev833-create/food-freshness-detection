"""Header and Navigation Components for FreshCheck AI."""

from typing import Any, Dict
import streamlit as st

from frontend.config import APP_NAME, APP_SUBTITLE


def render_hero_header() -> None:
    """Render top hero branding banner."""
    st.markdown(
        f"""
        <div class="fc-hero">
            <h1>🥗 {APP_NAME}</h1>
            <p>{APP_SUBTITLE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_connectivity_badge(conn_status: Dict[str, Any]) -> None:
    """Render discreet, user-friendly service status indicator.

    Args:
        conn_status: Dictionary containing backend status.
    """
    status = conn_status.get("status", "unknown")

    if status == "healthy":
        html = """
        <div class="fc-conn-pill fc-conn-online" title="Service operational">
            <div class="fc-conn-dot fc-dot-online"></div>
            <span>Service Operational</span>
        </div>
        """
    else:
        html = """
        <div class="fc-conn-pill fc-conn-offline" title="Service offline">
            <div class="fc-conn-dot fc-dot-offline"></div>
            <span>Service Offline</span>
        </div>
        """
    st.markdown(html, unsafe_allow_html=True)
