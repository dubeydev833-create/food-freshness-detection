"""FreshCheck AI - Modern Streamlit Web Application."""

import sys
from pathlib import Path
from typing import Any, Dict

from PIL import Image
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frontend.api_client import (
    BackendConnectionError,
    BackendTimeoutError,
    FreshCheckAPIClient,
)
from frontend.components.navbar import (
    render_connectivity_badge,
    render_hero_header,
)
from frontend.config import (
    APP_ICON,
    APP_NAME,
    DEFAULT_BACKEND_URL,
)
from frontend.views.analyzer import render_analyzer_view
from frontend.views.dashboard import render_dashboard_view
from frontend.views.history import render_history_view
from frontend.views.results import render_results_view


st.set_page_config(
    page_title=f"{APP_NAME} - Food Freshness",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css() -> None:
    """Load the application's custom stylesheet."""
    css_path = Path(__file__).parent / "assets" / "style.css"
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as css_file:
            st.markdown(
                f"<style>{css_file.read()}</style>",
                unsafe_allow_html=True,
            )


def init_session_state() -> None:
    """Initialize application session variables."""
    defaults = {
        "current_page": "Dashboard",
        "backend_url": DEFAULT_BACKEND_URL,
        "last_result": None,
        "last_image": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_active_client() -> FreshCheckAPIClient:
    """Create the API client using the configured backend URL."""
    return FreshCheckAPIClient(
        base_url=st.session_state["backend_url"]
    )


def main() -> None:
    """Run the FreshCheck AI application."""
    load_css()
    init_session_state()

    client = get_active_client()

    # Check backend connectivity without exposing developer settings.
    try:
        conn_status: Dict[str, Any] = client.check_health()
    except BackendConnectionError:
        conn_status = {"status": "offline", "url": client.base_url}
    except BackendTimeoutError:
        conn_status = {"status": "timeout", "url": client.base_url}
    except Exception:
        conn_status = {"status": "error", "url": client.base_url}

    # Clean user-facing sidebar navigation.
    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.8rem 0 1rem 0;">
                <div style="font-size: 1.65rem; font-weight: 800;
                            color: #10B981;">
                    FreshCheck <span style="color: #818CF8;">AI</span>
                </div>
                <div style="font-size: 0.78rem; color: #94A3B8;">
                    Smart Food Freshness Detection
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        render_connectivity_badge(conn_status)

        st.markdown(
            "<hr style='margin: 1rem 0; border-color: #334155;'/>",
            unsafe_allow_html=True,
        )

        nav_options = [
            "Dashboard",
            "Food Analyzer",
            "History & Analytics",
        ]

        page_to_nav = {
            "Dashboard": "Dashboard",
            "Analyzer": "Food Analyzer",
            "Results": "Food Analyzer",
            "History": "History & Analytics",
        }

        nav_to_page = {
            "Dashboard": "Dashboard",
            "Food Analyzer": "Analyzer",
            "History & Analytics": "History",
        }

        current_page = st.session_state["current_page"]
        selected_default = page_to_nav.get(
            current_page, "Dashboard"
        )

        selected_nav = st.radio(
            "Navigation",
            options=nav_options,
            index=nav_options.index(selected_default),
            label_visibility="collapsed",
        )

        if selected_nav != selected_default:
            st.session_state["current_page"] = nav_to_page[selected_nav]
            st.rerun()

        st.markdown(
            """
            <div style="padding-top: 1.5rem; font-size: 0.78rem;
                        color: #94A3B8; line-height: 1.6;">
                Analyze produce freshness using AI-powered
                image classification.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Main application header.
    render_hero_header()

    page = st.session_state["current_page"]

    if page == "Dashboard":
        try:
            history_data = client.get_history()
        except Exception:
            history_data = []

        def go_to_analyzer() -> None:
            st.session_state["current_page"] = "Analyzer"

        render_dashboard_view(
            history=history_data,
            on_navigate_analyzer=go_to_analyzer,
        )

    elif page == "Analyzer":

        def on_success(result: Dict[str, Any], img: Image.Image) -> None:
            st.session_state["last_result"] = result
            st.session_state["last_image"] = img
            st.session_state["current_page"] = "Results"

        render_analyzer_view(
            api_client=client,
            on_analysis_success=on_success,
        )

    elif page == "Results":
        result = st.session_state.get("last_result")
        img = st.session_state.get("last_image")

        if result is None:
            st.info("No analysis result is available yet.")

            if st.button("Open Food Analyzer"):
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

        render_history_view(
            api_client=client,
            on_navigate_analyzer=go_to_analyzer_from_history,
        )


if __name__ == "__main__":
    main()
