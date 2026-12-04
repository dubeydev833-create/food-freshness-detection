"""Results View for FreshCheck AI binary classification."""

from html import escape
from typing import Any, Callable, Dict, Optional

from PIL import Image
import streamlit as st

from frontend.components.charts import (
    create_confidence_gauge,
    create_probability_bar_chart,
)
from frontend.components.modals import render_safety_disclaimer
from frontend.components.recommendations import get_storage_recommendations
from frontend.config import (
    CATEGORY_ICONS,
    CLASS_COLORS,
    CLASS_ICONS,
    FRESHNESS_CLASSES,
)


def _normalize_confidence(value: Any) -> float:
    """Return confidence as a fraction between 0 and 1."""
    confidence = float(value)
    if confidence > 1.0:
        confidence /= 100.0
    return min(max(confidence, 0.0), 1.0)


def _normalize_probabilities(probabilities: Any, predicted_class: str) -> Dict[str, float]:
    """Return valid Fresh/Spoiled probabilities as fractions."""
    if not isinstance(probabilities, dict):
        probabilities = {}

    normalized: Dict[str, float] = {}
    for class_name in FRESHNESS_CLASSES:
        try:
            value = float(probabilities.get(class_name, 0.0))
        except (TypeError, ValueError):
            value = 0.0

        if value > 1.0:
            value /= 100.0

        normalized[class_name] = max(value, 0.0)

    total = sum(normalized.values())

    if total <= 0.0:
        normalized = {name: 0.0 for name in FRESHNESS_CLASSES}
        normalized[predicted_class] = 1.0
    else:
        normalized = {
            name: value / total
            for name, value in normalized.items()
        }

    return normalized


def render_results_view(
    result: Dict[str, Any],
    image: Optional[Image.Image],
    on_new_scan: Callable[[], None],
    on_view_history: Callable[[], None],
) -> None:
    """Render the detailed prediction results page for a completed scan."""
    predicted_class = result.get("predicted_class", "Fresh")

    if predicted_class not in FRESHNESS_CLASSES:
        st.error("The prediction returned an unsupported freshness class.")
        st.info("Please run the scan again or contact the project team.")
        render_safety_disclaimer()
        return

    confidence = _normalize_confidence(result.get("confidence", 0.0))
    conf_pct = round(confidence * 100, 1)
    probabilities = _normalize_probabilities(
        result.get("probabilities"),
        predicted_class,
    )

    category = result.get("category", "Food Item")
    metadata = result.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}

    is_mock = result.get("_is_mock", False)

    color_accent = CLASS_COLORS[predicted_class]
    icon = CLASS_ICONS[predicted_class]
    cat_icon = CATEGORY_ICONS.get(category, "🍽️")
    safe_category = escape(str(category))
    safe_class = escape(predicted_class)
    banner_class = f"fc-result-{predicted_class.lower()}"

    mock_banner = ""
    if is_mock:
        mock_banner = """
        <div style="background: #FEF3C7; color: #92400E; padding: 0.5rem 1rem;
                    border-radius: 8px; margin-bottom: 1rem; font-weight: 600;
                    font-size: 0.85rem; border: 1px solid #FDE68A;">
            ⚠️ TEST DATA MODE: This result was generated in isolated UI mode
            because the backend was offline.
        </div>
        """

    st.markdown(
        f"""
        {mock_banner}
        <div class="fc-result-banner {banner_class}">
            <div style="display: flex; align-items: center; justify-content: space-between;
                        flex-wrap: wrap; gap: 1rem;">
                <div>
                    <span style="font-size: 0.85rem; text-transform: uppercase;
                                 letter-spacing: 0.06em; font-weight: 700; color: #475569;">
                        Image-Based Freshness Assessment
                    </span>
                    <h2 style="margin: 0.2rem 0; color: #0F172A;
                               font-weight: 800; font-size: 2rem;">
                        {icon} {safe_class}
                    </h2>
                    <div style="font-size: 1rem; color: #334155;">
                        Food Category: <strong>{cat_icon} {safe_category}</strong>
                        · Confidence: <strong>{conf_pct}%</strong>
                    </div>
                </div>
                <div style="text-align: right;">
                    <div style="font-size: 2.5rem; font-weight: 800;
                                color: {color_accent};">
                        {conf_pct}%
                    </div>
                    <div style="font-size: 0.85rem; color: #64748B;">
                        Classification Confidence
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_act1, col_act2, _ = st.columns([1, 1, 2])

    with col_act1:
        if st.button("🔄 Scan Another Item", type="primary", use_container_width=True):
            on_new_scan()
            st.rerun()

    with col_act2:
        if st.button("📊 View Scan History", use_container_width=True):
            on_view_history()
            st.rerun()

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown(
            "<h4 style='color: #0F172A; font-weight: 700; margin-bottom: 0.8rem;'>"
            "Analyzed Image &amp; Storage Information</h4>",
            unsafe_allow_html=True,
        )

        if image is not None:
            st.image(
                image,
                caption=f"Analyzed {category} Sample",
                use_container_width=True,
            )

        st.markdown(
            """
            <div class="fc-card" style="margin-top: 1rem; padding: 1.1rem 1.3rem;">
                <div style="font-size: 0.82rem; font-weight: 700;
                            text-transform: uppercase; color: #64748B;
                            letter-spacing: 0.05em; margin-bottom: 0.6rem;">
                    Storage Information
                </div>
            """,
            unsafe_allow_html=True,
        )

        temp_c = metadata.get("temperature_celsius")
        condition = metadata.get("storage_condition")
        duration_days = metadata.get("storage_duration_days")
        duration_hours = metadata.get("storage_duration_hours")

        has_metadata = any(
            value is not None
            for value in (temp_c, condition, duration_days, duration_hours)
        )

        if has_metadata:
            if temp_c is not None:
                st.markdown(f"🌡️ **Storage Temperature**: {temp_c}°C")
            if condition:
                st.markdown(
                    f"❄️ **Storage Condition**: {escape(str(condition))}"
                )
            if duration_days is not None:
                st.markdown(f"⏱️ **Storage Duration**: {duration_days} days")
            elif duration_hours is not None:
                st.markdown(f"⏱️ **Storage Duration**: {duration_hours} hours")
        else:
            st.markdown(
                "<span style='color: #94A3B8; font-size: 0.9rem;'>"
                "No optional storage information was provided for this scan."
                "</span>",
                unsafe_allow_html=True,
            )

        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        st.markdown(
            "<h4 style='color: #0F172A; font-weight: 700; margin-bottom: 0.8rem;'>"
            "Class Probabilities &amp; Confidence</h4>",
            unsafe_allow_html=True,
        )

        bar_fig = create_probability_bar_chart(probabilities)
        st.plotly_chart(
            bar_fig,
            use_container_width=True,
            config={"displayModeBar": False},
        )

        gauge_fig = create_confidence_gauge(confidence, predicted_class)
        st.plotly_chart(
            gauge_fig,
            use_container_width=True,
            config={"displayModeBar": False},
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        "<h4 style='color: #0F172A; font-weight: 700; margin-bottom: 0.8rem;'>"
        "Storage Recommendations</h4>",
        unsafe_allow_html=True,
    )

    recommendations = get_storage_recommendations(
        category=category,
        predicted_class=predicted_class,
        temperature_celsius=temp_c,
        storage_condition=condition,
    )

    if recommendations.get("temperature_alert"):
        st.warning(recommendations["temperature_alert"])

    action_items = recommendations.get("action_items", [])
    items_html = "".join(
        f"<li class='fc-rec-item'><span>•</span><span>{escape(str(tip))}</span></li>"
        for tip in action_items
    )

    st.markdown(
        f"""
        <div class="fc-recommendation-box">
            <div style="font-weight: 700; color: #0F172A; font-size: 1rem;
                        margin-bottom: 0.6rem;">
                Recommended Actions for {safe_category} ({safe_class}):
            </div>
            <ul style="list-style: none; padding-left: 0; margin: 0;">
                {items_html}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_safety_disclaimer()
