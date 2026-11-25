"""Theme and Design System Engine for FreshCheck AI.

Provides comprehensive Dark Mode and Light Mode styling, typography rules,
branding accents, and Plotly chart color configuration.
"""

from typing import Any, Dict
import streamlit as st

# Theme definitions
THEMES: Dict[str, Dict[str, str]] = {
    "light": {
        "name": "light",
        "bg_canvas": "#F8FAFC",
        "bg_surface": "#FFFFFF",
        "bg_surface_subtle": "#F1F5F9",
        "bg_sidebar": "#FFFFFF",
        "border_color": "#E2E8F0",
        "border_color_hover": "#CBD5E1",
        "text_primary": "#0F172A",
        "text_body": "#334155",
        "text_muted": "#64748B",
        "accent_primary": "#10B981",
        "accent_hover": "#059669",
        "accent_subtle": "#ECFDF5",
        "brand_ai": "#6366F1",
        "card_shadow": "0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -2px rgba(0, 0, 0, 0.05)",
        "chart_paper_bg": "rgba(0,0,0,0)",
        "chart_plot_bg": "rgba(0,0,0,0)",
        "chart_grid": "#F1F5F9",
        "chart_text": "#334155",
        "chart_title": "#0F172A",
    },
    "dark": {
        "name": "dark",
        "bg_canvas": "#0B1220",
        "bg_surface": "#111827",
        "bg_surface_subtle": "#1E293B",
        "bg_sidebar": "#0F172A",
        "border_color": "#1F2937",
        "border_color_hover": "#374151",
        "text_primary": "#F8FAFC",
        "text_body": "#E2E8F0",
        "text_muted": "#94A3B8",
        "accent_primary": "#10B981",
        "accent_hover": "#34D399",
        "accent_subtle": "rgba(16, 185, 129, 0.12)",
        "brand_ai": "#818CF8",
        "card_shadow": "0 4px 6px -1px rgba(0, 0, 0, 0.35), 0 2px 4px -2px rgba(0, 0, 0, 0.25)",
        "chart_paper_bg": "rgba(0,0,0,0)",
        "chart_plot_bg": "rgba(0,0,0,0)",
        "chart_grid": "#1F2937",
        "chart_text": "#E2E8F0",
        "chart_title": "#F8FAFC",
    },
}


def get_current_theme() -> str:
    """Retrieve active theme from session state, defaulting to dark mode."""
    if "theme" not in st.session_state:
        st.session_state["theme"] = "dark"
    return st.session_state["theme"]


def toggle_theme() -> None:
    """Toggle between light and dark themes."""
    current = get_current_theme()
    st.session_state["theme"] = "light" if current == "dark" else "dark"


def get_theme_palette(theme_name: str = None) -> Dict[str, str]:
    """Get color palette dictionary for active theme."""
    t = theme_name or get_current_theme()
    return THEMES.get(t, THEMES["dark"])


def get_brand_logo_html(size_rem: float = 1.4, show_tagline: bool = False) -> str:
    """Generate high-end SaaS logo treatment with emerald 'FreshCheck' and gradient 'AI'."""
    tagline_html = (
        "<div style='font-size: 0.72rem; color: #94A3B8; font-weight: 500; margin-top: 2px;'>Smart Food Freshness Platform</div>"
        if show_tagline
        else ""
    )
    return (
        f'<div style="display: flex; align-items: center; gap: 0.6rem; user-select: none;">'
        f'<span style="font-size: {size_rem * 1.3}rem; line-height: 1;">🥗</span>'
        f'<div style="display: flex; flex-direction: column;">'
        f'<div style="font-size: {size_rem}rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1;">'
        f'<span style="color: #10B981;">FreshCheck</span>'
        f'<span style="background: linear-gradient(135deg, #6366F1 0%, #38BDF8 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-left: 0.2rem; font-weight: 900;">AI</span>'
        f'</div>'
        f'{tagline_html}'
        f'</div>'
        f'</div>'
    )


def get_theme_css(theme_name: str = None) -> str:
    """Generate comprehensive dynamic CSS overrides for active theme."""
    theme = get_theme_palette(theme_name)
    is_dark = theme["name"] == "dark"

    css = f"""
    <style>
    /* Theme Root Variables */
    :root {{
        --fc-bg-canvas: {theme["bg_canvas"]};
        --fc-bg-surface: {theme["bg_surface"]};
        --fc-bg-subtle: {theme["bg_surface_subtle"]};
        --fc-border: {theme["border_color"]};
        --fc-border-hover: {theme["border_color_hover"]};
        --fc-text-primary: {theme["text_primary"]};
        --fc-text-body: {theme["text_body"]};
        --fc-text-muted: {theme["text_muted"]};
        --fc-primary: {theme["accent_primary"]};
        --fc-primary-hover: {theme["accent_hover"]};
        --fc-shadow: {theme["card_shadow"]};
    }}

    /* Global Streamlit Canvas & Body */
    .stApp, [data-testid="stAppViewContainer"] {{
        background-color: var(--fc-bg-canvas) !important;
        color: var(--fc-text-body) !important;
    }}

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {{
        background-color: {theme["bg_sidebar"]} !important;
        border-right: 1px solid var(--fc-border) !important;
    }}
    section[data-testid="stSidebar"] * {{
        color: var(--fc-text-body);
    }}

    /* Main Container Padding */
    .block-container {{
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
        max-width: 1200px !important;
    }}

    /* SaaS Header Hero Card */
    .fc-hero {{
        background: linear-gradient(135deg, #064E3B 0%, #065F46 45%, #047857 100%) !important;
        border-radius: 16px !important;
        padding: 2.2rem 2.4rem !important;
        color: #FFFFFF !important;
        box-shadow: 0 12px 28px -6px rgba(6, 78, 59, 0.35) !important;
        margin-bottom: 2rem !important;
        border: 1px solid rgba(16, 185, 129, 0.25) !important;
    }}
    .fc-hero h1 {{
        color: #FFFFFF !important;
        font-weight: 800 !important;
        letter-spacing: -0.03em !important;
        margin: 0 0 0.4rem 0 !important;
    }}
    .fc-hero p {{
        color: #D1FAE5 !important;
        font-size: 1.05rem !important;
        margin: 0 !important;
    }}

    /* Standardized Surface Cards */
    .fc-card {{
        background: var(--fc-bg-surface) !important;
        border: 1px solid var(--fc-border) !important;
        border-radius: 14px !important;
        padding: 1.4rem !important;
        box-shadow: var(--fc-shadow) !important;
        color: var(--fc-text-body) !important;
        margin-bottom: 1.25rem !important;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }}
    .fc-card:hover {{
        border-color: var(--fc-border-hover) !important;
    }}
    .fc-card h3, .fc-card h4 {{
        color: var(--fc-text-primary) !important;
    }}

    /* Metric Cards */
    .fc-stat-card {{
        background: var(--fc-bg-surface) !important;
        border: 1px solid var(--fc-border) !important;
        border-radius: 14px !important;
        padding: 1.3rem 1.4rem !important;
        box-shadow: var(--fc-shadow) !important;
        color: var(--fc-text-body) !important;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        height: 100%;
        transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
    }}
    .fc-stat-card:hover {{
        transform: translateY(-2px);
        border-color: var(--fc-border-hover) !important;
    }}
    .fc-stat-title {{
        color: var(--fc-text-muted) !important;
        font-size: 0.8rem !important;
        font-weight: 700 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
    }}
    .fc-stat-val {{
        color: var(--fc-text-primary) !important;
        font-size: 2.1rem !important;
        font-weight: 800 !important;
        line-height: 1.1 !important;
        margin: 0.4rem 0 !important;
    }}
    .fc-stat-sub {{
        color: var(--fc-text-muted) !important;
        font-size: 0.82rem !important;
    }}

    /* Top Navigation Bar Component */
    .fc-top-nav {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.75rem 1.25rem;
        background: var(--fc-bg-surface);
        border: 1px solid var(--fc-border);
        border-radius: 14px;
        margin-bottom: 1.5rem;
        box-shadow: var(--fc-shadow);
        gap: 1rem;
        flex-wrap: wrap;
    }}

    /* Feature Category Card */
    .fc-cat-card {{
        background: var(--fc-bg-surface);
        border: 1px solid var(--fc-border);
        border-radius: 14px;
        padding: 1.25rem;
        height: 100%;
        transition: all 0.2s ease;
    }}
    .fc-cat-card:hover {{
        border-color: var(--fc-primary);
        transform: translateY(-2px);
    }}
    .fc-cat-title {{
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--fc-text-primary);
        margin: 0.4rem 0 0.3rem 0;
    }}
    .fc-cat-desc {{
        font-size: 0.85rem;
        color: var(--fc-text-muted);
        line-height: 1.45;
    }}

    /* Empty State */
    .fc-empty-state {{
        background: var(--fc-bg-surface) !important;
        border: 2px dashed var(--fc-border) !important;
        border-radius: 16px !important;
        padding: 3rem 1.5rem !important;
        text-align: center !important;
        margin: 1.5rem 0 !important;
    }}
    .fc-empty-title {{
        color: var(--fc-text-primary) !important;
        font-size: 1.3rem !important;
        font-weight: 700 !important;
    }}
    .fc-empty-desc {{
        color: var(--fc-text-muted) !important;
        font-size: 0.92rem !important;
    }}

    /* Disclaimer Card */
    .fc-disclaimer-card {{
        background: {"rgba(245, 158, 11, 0.08)" if is_dark else "#FFFBEB"} !important;
        border: 1px solid {"#B45309" if is_dark else "#FDE68A"} !important;
        border-left: 5px solid #F59E0B !important;
        border-radius: 12px !important;
        padding: 1.1rem 1.4rem !important;
        font-size: 0.88rem !important;
        line-height: 1.55 !important;
        color: {"#FDE68A" if is_dark else "#78350F"} !important;
        margin: 1.5rem 0 !important;
    }}

    /* How It Works Step */
    .fc-step-box {{
        background: var(--fc-bg-surface);
        border: 1px solid var(--fc-border);
        border-radius: 12px;
        padding: 1.2rem;
        height: 100%;
    }}
    .fc-step-num {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 32px;
        height: 32px;
        border-radius: 8px;
        background: var(--fc-primary);
        color: #FFFFFF;
        font-weight: 800;
        font-size: 0.9rem;
        margin-bottom: 0.75rem;
    }}

    /* Form & Input Overrides */
    div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {{
        background-color: {theme["bg_surface_subtle"]} !important;
        border-color: var(--fc-border) !important;
        color: var(--fc-text-primary) !important;
        border-radius: 8px !important;
    }}
    input, textarea {{
        color: var(--fc-text-primary) !important;
    }}
    label {{
        color: var(--fc-text-primary) !important;
        font-weight: 600 !important;
    }}

    /* Modern Primary Buttons */
    div.stButton > button:first-child {{
        background-color: var(--fc-primary) !important;
        color: #FFFFFF !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        border: none !important;
        padding: 0.55rem 1.25rem !important;
        transition: all 0.2s ease !important;
    }}
    div.stButton > button:first-child:hover {{
        background-color: var(--fc-primary-hover) !important;
        box-shadow: 0 4px 12px rgba(16, 185, 129, 0.35) !important;
        color: #FFFFFF !important;
    }}

    /* Secondary Buttons */
    div.stButton > button[kind="secondary"] {{
        background-color: var(--fc-bg-subtle) !important;
        color: var(--fc-text-primary) !important;
        border: 1px solid var(--fc-border) !important;
    }}
    div.stButton > button[kind="secondary"]:hover {{
        border-color: var(--fc-primary) !important;
        color: var(--fc-primary) !important;
    }}

    /* Streamlit Segmented Control / Radio */
    div[data-testid="stRadio"] > div {{
        background: var(--fc-bg-subtle);
        padding: 4px;
        border-radius: 10px;
        border: 1px solid var(--fc-border);
    }}
    </style>
    """
    return css
