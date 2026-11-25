"""Header and Navigation Components for FreshCheck AI.

Provides SaaS top navigation bar, brand logo treatment, theme toggle,
user profile status pill, and backward-compatible hero headers.
"""

from typing import Any, Callable, Dict, Optional
import streamlit as st

from frontend.auth_utils import get_current_user, is_authenticated
from frontend.config import APP_ICON, APP_NAME, APP_SUBTITLE
from frontend.theme import get_brand_logo_html, get_current_theme, toggle_theme


def render_hero_header() -> None:
    """Render top hero branding banner (backward-compatible)."""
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


def render_top_navbar(
    current_page: str,
    on_navigate: Callable[[str], None],
    on_toggle_theme: Optional[Callable[[], None]] = None,
    on_auth_click: Optional[Callable[[], None]] = None,
    on_logout: Optional[Callable[[], None]] = None,
) -> None:
    """Render modern, commercial SaaS top navigation bar.

    Includes brand logo with gradient accent, main page links,
    theme switcher (Light/Dark mode), and user profile or auth action.

    Args:
        current_page: Currently active page identifier ('Dashboard', 'Analyzer', 'Results', 'History', 'Auth').
        on_navigate: Callback invoked with destination page name.
        on_toggle_theme: Optional callback for theme toggle.
        on_auth_click: Optional callback to open Sign In / Sign Up view.
        on_logout: Optional callback to log out user.
    """
    active_theme = get_current_theme()
    theme_btn_label = "☀️ Light" if active_theme == "dark" else "🌙 Dark"

    with st.container():
        col_logo, col_nav, col_theme, col_user = st.columns([3.0, 4.2, 1.3, 2.5], vertical_alignment="center")

        with col_logo:
            st.markdown(get_brand_logo_html(size_rem=1.28, show_tagline=False), unsafe_allow_html=True)

        with col_nav:
            c_home, c_ana, c_hist = st.columns([1, 1.2, 1.2])
            with c_home:
                home_type = "primary" if current_page == "Dashboard" else "secondary"
                if st.button("🏠 Home", key="nav_btn_home", use_container_width=True, type=home_type):
                    on_navigate("Dashboard")
                    st.rerun()

            with c_ana:
                ana_type = "primary" if current_page in ("Analyzer", "Results") else "secondary"
                if st.button("🔬 Analyzer", key="nav_btn_ana", use_container_width=True, type=ana_type):
                    on_navigate("Analyzer")
                    st.rerun()

            with c_hist:
                hist_type = "primary" if current_page == "History" else "secondary"
                if st.button("📊 Analytics", key="nav_btn_hist", use_container_width=True, type=hist_type):
                    on_navigate("History")
                    st.rerun()

        with col_theme:
            if st.button(theme_btn_label, key="nav_btn_theme", use_container_width=True, type="secondary"):
                if on_toggle_theme:
                    on_toggle_theme()
                else:
                    toggle_theme()
                st.rerun()

        with col_user:
            if is_authenticated():
                user = get_current_user() or {}
                user_name = user.get("name", "User").split()[0]
                c_pill, c_out = st.columns([1.5, 1.0])
                with c_pill:
                    st.markdown(
                        f"""
                        <div style="display: flex; align-items: center; gap: 0.4rem; padding: 0.35rem 0.6rem;
                                    background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3);
                                    border-radius: 9999px; font-size: 0.82rem; font-weight: 600; color: #10B981;
                                    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;">
                            <span>👤</span>
                            <span>{user_name}</span>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with c_out:
                    if st.button("Logout", key="nav_btn_logout", use_container_width=True, type="secondary"):
                        if on_logout:
                            on_logout()
                        st.rerun()
            else:
                auth_type = "primary" if current_page == "Auth" else "secondary"
                if st.button("🔑 Sign In", key="nav_btn_signin", use_container_width=True, type=auth_type):
                    if on_auth_click:
                        on_auth_click()
                    else:
                        on_navigate("Auth")
                    st.rerun()

    # Subtle divider below top navigation
    st.markdown(
        "<hr style='margin: 0.6rem 0 1.2rem 0; border: none; border-top: 1px solid var(--fc-border, #E2E8F0);'/>",
        unsafe_allow_html=True,
    )
