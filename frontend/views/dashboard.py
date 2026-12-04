"""Modern Home Dashboard for FreshCheck AI."""

from html import escape
from textwrap import dedent
from typing import Any, Callable, Dict, List

import streamlit as st

from frontend.components.metrics_cards import render_metrics_row
from frontend.components.modals import render_empty_state
from frontend.config import CATEGORY_ICONS, CLASS_ICONS, FRESHNESS_CLASSES




def _render_html(markup: str, unsafe_allow_html: bool = True) -> None:
    """Render HTML directly without Markdown parsing."""
    st.html(dedent(markup))

def render_dashboard_view(
    history: List[Dict[str, Any]],
    on_navigate_analyzer: Callable[[], None],
) -> None:
    """Render a modern dashboard using actual prediction history."""

    # Welcome panel
    _render_html(
        """
        <div class="fc-card" style="
            padding: 1.8rem 2rem;
            border-left: 4px solid #10B981;
            margin-bottom: 1.3rem;
        ">
            <div style="
                color: #10B981;
                font-size: 0.78rem;
                font-weight: 800;
                letter-spacing: 0.1em;
                text-transform: uppercase;
                margin-bottom: 0.6rem;
            ">SMART FOOD FRESHNESS ANALYSIS</div>

            <h2 style="
                margin: 0 0 0.7rem 0;
                color: #F8FAFC;
                font-size: 1.8rem;
                font-weight: 800;
            ">Know Your Food. Choose Fresh.</h2>

            <p style="
                color: #94A3B8;
                font-size: 0.95rem;
                line-height: 1.7;
                max-width: 760px;
                margin-bottom: 0;
            ">
                Analyze fruit and vegetable images with AI-powered
                freshness classification. Get an image-based prediction
                of whether your produce appears Fresh or Spoiled.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    action_col, _ = st.columns([1.35, 3.65])

    with action_col:
        if st.button(
            "Launch Food Analyzer",
            use_container_width=True,
            type="primary",
        ):
            on_navigate_analyzer()
            st.rerun()

    # Real history metrics
    _render_html(
        """
        <div style="
            margin-top: 1.6rem;
            margin-bottom: 0.8rem;
            color: #F8FAFC;
            font-size: 1.15rem;
            font-weight: 750;
        ">Your Freshness Overview</div>
        """,
        unsafe_allow_html=True,
    )

    render_metrics_row(history)

    # Supported produce
    _render_html(
        """
        <div style="
            margin-top: 1.8rem;
            margin-bottom: 0.8rem;
            color: #F8FAFC;
            font-size: 1.15rem;
            font-weight: 750;
        ">Supported Produce</div>
        <p style="color: #94A3B8; font-size: 0.88rem; margin-bottom: 1rem;">
            Analyze these six fruit and vegetable types.
        </p>
        """,
        unsafe_allow_html=True,
    )

    produce = [
        ("Apple", "FRUIT"),
        ("Banana", "FRUIT"),
        ("Orange", "FRUIT"),
        ("Cucumber", "VEGETABLE"),
        ("Potato", "VEGETABLE"),
        ("Tomato", "VEGETABLE"),
    ]

    columns = st.columns(3)

    for index, (name, category) in enumerate(produce):
        with columns[index % 3]:
            _render_html(
                f"""
                <div class="fc-card" style="
                    padding: 1rem 1.1rem;
                    margin-bottom: 0.8rem;
                    border-top: 2px solid #10B981;
                ">
                    <div style="
                        color: #F8FAFC;
                        font-size: 1rem;
                        font-weight: 750;
                    ">{name}</div>
                    <div style="
                        color: #94A3B8;
                        font-size: 0.7rem;
                        font-weight: 700;
                        letter-spacing: 0.08em;
                        margin-top: 0.35rem;
                    ">{category}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # How it works
    _render_html(
        """
        <div style="
            margin-top: 1.3rem;
            margin-bottom: 0.9rem;
            color: #F8FAFC;
            font-size: 1.15rem;
            font-weight: 750;
        ">How FreshCheck AI Works</div>
        """,
        unsafe_allow_html=True,
    )

    steps = [
        (
            "01",
            "Upload or Capture",
            "Choose a produce image or capture one using your camera.",
        ),
        (
            "02",
            "AI Image Analysis",
            "The trained vision model analyzes the submitted image.",
        ),
        (
            "03",
            "Freshness Result",
            "View the Fresh or Spoiled prediction and its confidence.",
        ),
    ]

    step_columns = st.columns(3)

    for column, (number, heading, description) in zip(step_columns, steps):
        with column:
            _render_html(
                f"""
                <div class="fc-card" style="
                    height: 100%;
                    padding: 1.2rem;
                    border-top: 2px solid #10B981;
                ">
                    <div style="
                        color: #10B981;
                        font-size: 0.8rem;
                        font-weight: 800;
                        letter-spacing: 0.08em;
                    ">STEP {number}</div>
                    <h4 style="
                        color: #F8FAFC;
                        font-size: 1rem;
                        margin: 0.65rem 0;
                    ">{heading}</h4>
                    <p style="
                        color: #94A3B8;
                        font-size: 0.84rem;
                        line-height: 1.55;
                        margin: 0;
                    ">{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Recent scan history
    _render_html(
        """
        <div style="
            margin-top: 1.8rem;
            margin-bottom: 0.9rem;
            color: #F8FAFC;
            font-size: 1.15rem;
            font-weight: 750;
        ">Recent Scan History</div>
        """,
        unsafe_allow_html=True,
    )

    if not history:
        clicked = render_empty_state(
            title="No Scans Recorded Yet",
            description=(
                "Your recent scans and freshness predictions will "
                "appear here after your first analysis."
            ),
            icon="🔎",
            button_label="Analyze Your First Item",
        )

        if clicked:
            on_navigate_analyzer()
            st.rerun()

        return

    for item in history[:5]:
        category = escape(str(item.get("category", "Produce")))
        category_icon = CATEGORY_ICONS.get(
            item.get("category", ""),
            "●",
        )

        predicted_class = str(item.get("predicted_class", "Unknown"))
        safe_class = escape(predicted_class)

        confidence = item.get("confidence", 0.0)

        try:
            confidence = float(confidence)
            confidence_pct = (
                confidence * 100 if confidence <= 1.0 else confidence
            )
            confidence_pct = max(0.0, min(100.0, confidence_pct))
        except (TypeError, ValueError):
            confidence_pct = 0.0

        timestamp = escape(str(item.get("timestamp", "Recent")))

        badge_class = (
            f"fc-badge-{predicted_class.lower()}"
            if predicted_class in FRESHNESS_CLASSES
            else ""
        )

        class_icon = CLASS_ICONS.get(predicted_class, "•")

        temperature = item.get("temperature_celsius")
        condition = item.get("storage_condition")

        metadata = []

        if temperature is not None:
            metadata.append(f"{escape(str(temperature))}°C")

        if condition:
            metadata.append(escape(str(condition)))

        metadata_text = " · ".join(metadata)

        mock_tag = (
            '<span style="color: #FBBF24; font-size: 0.7rem; '
            'font-weight: 700;">TEST DATA</span>'
            if item.get("_is_mock", False)
            else ""
        )

        _render_html(
            f"""
            <div class="fc-card" style="
                display: flex;
                align-items: center;
                justify-content: space-between;
                flex-wrap: wrap;
                gap: 0.9rem;
                padding: 1rem 1.2rem;
                margin-bottom: 0.7rem;
            ">
                <div style="
                    display: flex;
                    align-items: center;
                    gap: 0.9rem;
                ">
                    <div style="
                        width: 44px;
                        height: 44px;
                        display: flex;
                        align-items: center;
                        justify-content: center;
                        background: #1E293B;
                        border: 1px solid #374151;
                        border-radius: 11px;
                        font-size: 1.4rem;
                    ">{category_icon}</div>

                    <div>
                        <div style="
                            color: #F8FAFC;
                            font-weight: 750;
                            font-size: 0.95rem;
                        ">{category} {mock_tag}</div>

                        <div style="
                            color: #94A3B8;
                            font-size: 0.77rem;
                            margin-top: 0.25rem;
                        ">{timestamp}</div>

                        <div style="
                            color: #64748B;
                            font-size: 0.75rem;
                        ">{metadata_text}</div>
                    </div>
                </div>

                <div style="text-align: right;">
                    <span class="fc-badge {badge_class}">
                        {class_icon} {safe_class}
                    </span>

                    <div style="
                        color: #94A3B8;
                        font-size: 0.78rem;
                        margin-top: 0.35rem;
                    ">{confidence_pct:.1f}% confidence</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
