"""FreshCheck AI — Web Application.

Full frontend application orchestrating the Home Dashboard, Food Analyzer,
Prediction Results display, Historical Analytics, and backend integration.
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path so 'frontend' package is always resolvable
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from typing import Any, Dict, List, Optional
from PIL import Image
import streamlit as st

from frontend.api_client import (
    BackendConnectionError,
    BackendTimeoutError,
    FreshCheckAPIClient,
)
from frontend.components.navbar import render_connectivity_badge, render_hero_header
from frontend.config import (
    APP_ICON,
    APP_NAME,
    APP_SUBTITLE,
    get_backend_url,
)
from frontend.views.analyzer import render_analyzer_view
from frontend.views.dashboard import render_dashboard_view
from frontend.views.history import render_history_view
from frontend.views.results import render_results_view

# Configure Streamlit page settings
st.set_page_config(
    page_title=f"{APP_NAME} — Food Freshness Detection",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css() -> None:
    """Inject custom design system CSS."""
    css_path = Path(__file__).parent / "assets" / "style.css"
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            custom_css = f.read()
        st.markdown(f"<style>{custom_css}</style>", unsafe_allow_html=True)


def init_session_state() -> None:
    """Initialize app-wide session variables."""
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Dashboard"
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "last_image" not in st.session_state:
        st.session_state["last_image"] = None


def get_active_client() -> FreshCheckAPIClient:
    """Instantiate production API client using configured backend URL."""
    return FreshCheckAPIClient(base_url=get_backend_url())


def main() -> None:
    """Main application loop."""
    load_css()
    init_session_state()

    client = get_active_client()

    # Probe backend health
    conn_status: Dict[str, Any] = {}
    try:
        conn_status = client.check_health()
    except BackendConnectionError:
        conn_status = {"status": "offline"}
    except BackendTimeoutError:
        conn_status = {"status": "timeout"}
    except Exception:
        conn_status = {"status": "error"}

    # Sidebar
    with st.sidebar:
        st.markdown(
            f"""
            <div style="display: flex; align-items: center; gap: 0.75rem; margin-bottom: 1.2rem;">
                <span style="font-size: 2.2rem;">{APP_ICON}</span>
                <div>
                    <h2 style="margin: 0; font-size: 1.3rem; font-weight: 800; color: #0F172A;">{APP_NAME}</h2>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Discreet connection status
        render_connectivity_badge(conn_status)

        st.markdown("<hr style='margin: 1.2rem 0; border: none; border-top: 1px solid #E2E8F0;'/>", unsafe_allow_html=True)

        # Main Navigation
        nav_options = [
            "🏠 Home Dashboard",
            "🔬 Food Analyzer",
            "📊 History & Analytics",
        ]

        current_page = st.session_state["current_page"]
        page_index_map = {
            "Dashboard": 0,
            "Analyzer": 1,
            "Results": 1,
            "History": 2,
        }
        active_idx = page_index_map.get(current_page, 0)

        selected_nav = st.radio(
            "Navigation Menu",
            options=nav_options,
            index=active_idx,
            label_visibility="collapsed",
        )

        # Update page state when sidebar changes
        if selected_nav == "🏠 Home Dashboard" and current_page != "Dashboard":
            st.session_state["current_page"] = "Dashboard"
            st.rerun()
        elif selected_nav == "🔬 Food Analyzer" and current_page not in ("Analyzer", "Results"):
            st.session_state["current_page"] = "Analyzer"
            st.rerun()
        elif selected_nav == "📊 History & Analytics" and current_page != "History":
            st.session_state["current_page"] = "History"
            st.rerun()

    # Top Hero Branding
    render_hero_header()

    # Route to Views
    page = st.session_state["current_page"]

    if page == "Dashboard":
        history_data = []
        try:
            history_data = client.get_history()
        except Exception:
            history_data = []

        def go_to_analyzer() -> None:
            st.session_state["current_page"] = "Analyzer"

        render_dashboard_view(history=history_data, on_navigate_analyzer=go_to_analyzer)

    elif page == "Analyzer":
        def on_success(result: Dict[str, Any], img: Image.Image) -> None:
            st.session_state["last_result"] = result
            st.session_state["last_image"] = img
            st.session_state["current_page"] = "Results"

        render_analyzer_view(api_client=client, on_analysis_success=on_success)

    elif page == "Results":
        result = st.session_state.get("last_result")
        img = st.session_state.get("last_image")

        if result is None:
            st.info("No active result found. Please submit an image in the Analyzer.")
            if st.button("Go to Analyzer"):
                st.session_state["current_page"] = "Analyzer"
                st.rerun()
        else:
            def on_new_scan() -> None:
                st.session_state["last_result"] = None
                st.session_state["last_image"] = None
                st.session_state["current_page"] = "Analyzer"

            def on_view_history() -> None:
                st.session_state["current_page"] = "History"

            render_results_view(
                result=result,
                image=img,
                on_new_scan=on_new_scan,
                on_view_history=on_view_history,
            )

    elif page == "History":
        def go_to_analyzer_from_history() -> None:
            st.session_state["current_page"] = "Analyzer"

        render_history_view(api_client=client, on_navigate_analyzer=go_to_analyzer_from_history)


if __name__ == "__main__":
    main()
