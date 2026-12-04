"""Branding and connectivity components for FreshCheck AI."""

from html import escape
from typing import Any, Dict

import streamlit as st

from frontend.config import APP_NAME


def render_hero_header() -> None:
    """Render the premium FreshCheck AI hero banner."""
    st.markdown(
        """
        <div class="fc-hero">
            <div class="fc-hero-content">
                <div class="fc-brand-mark">✦</div>
                <div>
                    <h1>
                        FreshCheck
                        <span class="fc-brand-ai">AI</span>
                    </h1>
                    <p>Smart Food Freshness Detection Platform</p>
                </div>
            </div>
            <div class="fc-hero-tagline">
                Intelligent insights for fresher choices
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_connectivity_badge(conn_status: Dict[str, Any]) -> None:
    """Render the backend connection status indicator."""
    status = conn_status.get("status", "unknown")
    latency = conn_status.get("latency_ms", 0.0)
    url = escape(str(conn_status.get("url", "")), quote=True)

    if status == "healthy":
        html = f"""
        <div class="fc-conn-pill fc-conn-online"
             title="Connected to {url}">
            <div class="fc-conn-dot fc-dot-online"></div>
            <span>Service Operational · {latency}ms</span>
        </div>
        """
    else:
        html = f"""
        <div class="fc-conn-pill fc-conn-offline"
             title="Service unavailable at {url}">
            <div class="fc-conn-dot fc-dot-offline"></div>
            <span>Service Temporarily Unavailable</span>
        </div>
        """

    st.markdown(html, unsafe_allow_html=True)
