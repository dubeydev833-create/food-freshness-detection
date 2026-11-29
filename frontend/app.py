"""FreshCheck AI — Web Application.

Full frontend application orchestrating the Home Dashboard, Food Analyzer,
Prediction Results display, Historical Analytics, User Authentication,
Theme Engine (Light/Dark Mode), and backend integration.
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
from frontend.auth_utils import (
    clear_auth_session,
    get_auth_token,
    get_current_user,
    is_authenticated,
)
from frontend.components.navbar import (
    render_connectivity_badge,
    render_hero_header,
    render_top_navbar,
)
from frontend.config import (
    APP_ICON,
    APP_NAME,
    APP_SUBTITLE,
    get_backend_url,
)
from frontend.theme import (
    get_brand_logo_html,
    get_current_theme,
    get_theme_css,
    toggle_theme,
)
from frontend.views.analytics import render_analytics_view
from frontend.views.analyzer import render_analyzer_view
from frontend.views.auth import render_auth_view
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
    """Inject custom design system CSS and dynamic theme CSS."""
    css_path = Path(__file__).parent / "assets" / "style.css"
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            custom_css = f.read()
        st.markdown(f"<style>{custom_css}</style>", unsafe_allow_html=True)
    st.markdown(get_theme_css(), unsafe_allow_html=True)


def init_session_state() -> None:
    """Initialize app-wide session variables."""
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Dashboard"
    if "last_result" not in st.session_state:
        st.session_state["last_result"] = None
    if "last_image" not in st.session_state:
        st.session_state["last_image"] = None
    if "theme" not in st.session_state:
        st.session_state["theme"] = "dark"


def get_active_client() -> FreshCheckAPIClient:
    """Instantiate production API client using configured backend URL."""
    return FreshCheckAPIClient(base_url=get_backend_url())


def main() -> None:
    """Main application loop."""
    init_session_state()
    load_css()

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

    # Sidebar Navigation & Status
    with st.sidebar:
        st.markdown(
            f'<div style="margin-bottom: 1.2rem;">{get_brand_logo_html(size_rem=1.25, show_tagline=True)}</div>',
            unsafe_allow_html=True,
        )

        # Discreet connection status
        render_connectivity_badge(conn_status)

        st.markdown(
            "<hr style='margin: 1.0rem 0; border: none; border-top: 1px solid var(--fc-border, #E2E8F0);'/>",
            unsafe_allow_html=True,
        )

        # Main Navigation Options
        nav_options = [
            "🏠 Home Dashboard",
            "🔬 Food Analyzer",
            "📊 Dataset Analytics",
            "📋 Scan History",
        ]

        current_page = st.session_state["current_page"]
        page_index_map = {
            "Dashboard": 0,
            "Analyzer": 1,
            "Results": 1,
            "Analytics": 2,
            "History": 3,
        }
        active_idx = page_index_map.get(current_page, 0)

        selected_nav = st.radio(
            "Navigation Menu",
            options=nav_options,
            index=active_idx,
            label_visibility="collapsed",
        )

        # Synchronize sidebar with current_page state
        if selected_nav == "🏠 Home Dashboard" and current_page != "Dashboard":
            st.session_state["current_page"] = "Dashboard"
            st.rerun()
        elif selected_nav == "🔬 Food Analyzer" and current_page not in ("Analyzer", "Results"):
            st.session_state["current_page"] = "Analyzer"
            st.rerun()
        elif selected_nav == "📊 Dataset Analytics" and current_page != "Analytics":
            st.session_state["current_page"] = "Analytics"
            st.rerun()
        elif selected_nav == "📋 Scan History" and current_page != "History":
            st.session_state["current_page"] = "History"
            st.rerun()

        st.markdown(
            "<hr style='margin: 1.0rem 0; border: none; border-top: 1px solid var(--fc-border, #E2E8F0);'/>",
            unsafe_allow_html=True,
        )

        # User Profile / Auth Status in Sidebar Footer
        if is_authenticated():
            user = get_current_user() or {}
            st.markdown(
                f"""
                <div style="padding: 0.75rem; background: var(--fc-bg-subtle, #1E293B); border-radius: 8px; border: 1px solid var(--fc-border, #334155);">
                    <div style="font-size: 0.82rem; font-weight: 700; color: #10B981;">👤 Signed In</div>
                    <div style="font-size: 0.9rem; font-weight: 600; color: var(--fc-text-primary, #F8FAFC);">{user.get('name', 'User')}</div>
                    <div style="font-size: 0.75rem; color: var(--fc-text-muted, #94A3B8);">{user.get('email', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            if st.button("🔑 Sign In / Sign Up", key="sidebar_auth_btn", use_container_width=True, type="secondary"):
                st.session_state["current_page"] = "Auth"
                st.rerun()

    # Callbacks for Top Navigation Bar
    def handle_navigate(dest_page: str) -> None:
        st.session_state["current_page"] = dest_page

    def handle_auth_click() -> None:
        st.session_state["current_page"] = "Auth"

    def handle_logout() -> None:
        token = get_auth_token()
        if token:
            try:
                client.logout(token=token)
            except Exception:
                pass
        clear_auth_session()
        st.session_state["current_page"] = "Dashboard"

    # Render Modern Top Navigation Bar
    render_top_navbar(
        current_page=st.session_state["current_page"],
        on_navigate=handle_navigate,
        on_toggle_theme=toggle_theme,
        on_auth_click=handle_auth_click,
        on_logout=handle_logout,
    )

    # Route to Selected View
    page = st.session_state["current_page"]

    if page == "Dashboard":
        history_data = []
        try:
            token = get_auth_token()
            history_data = client.get_history(token=token)
        except Exception:
            history_data = []

        def go_to_analyzer() -> None:
            st.session_state["current_page"] = "Analyzer"

        def go_to_analytics() -> None:
            st.session_state["current_page"] = "Analytics"

        def go_to_history() -> None:
            st.session_state["current_page"] = "History"

        render_dashboard_view(
            history=history_data,
            on_navigate_analyzer=go_to_analyzer,
            on_navigate_analytics=go_to_analytics,
            on_navigate_history=go_to_history,
        )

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

    elif page == "Analytics":
        def go_to_analyzer_from_analytics() -> None:
            st.session_state["current_page"] = "Analyzer"

        render_analytics_view(on_navigate_analyzer=go_to_analyzer_from_analytics)

    elif page == "History":
        def go_to_analyzer_from_history() -> None:
            st.session_state["current_page"] = "Analyzer"

        render_history_view(api_client=client, on_navigate_analyzer=go_to_analyzer_from_history)

    elif page == "Auth":
        def on_auth_success(*args: Any, **kwargs: Any) -> None:
            st.session_state["current_page"] = "Dashboard"
            st.rerun()

        render_auth_view(api_client=client, on_login_success=on_auth_success)


if __name__ == "__main__":
    main()
