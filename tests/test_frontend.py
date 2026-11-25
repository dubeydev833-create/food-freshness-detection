"""Unit and Integration Tests for FreshCheck AI Frontend (Member 4).

Validates application configuration, API client resilience, Plotly chart generation,
storage recommendations, metric calculations, and error handling.
"""

import io
import json
from unittest.mock import MagicMock, patch
from PIL import Image
import plotly.graph_objects as go
import pytest

from frontend.api_client import (
    BackendAPIError,
    BackendConnectionError,
    BackendTimeoutError,
    FreshCheckAPIClient,
    MockFreshCheckClient,
)
from frontend.components.charts import (
    create_category_distribution_chart,
    create_confidence_gauge,
    create_freshness_donut_chart,
    create_probability_bar_chart,
    create_timeline_chart,
)
from frontend.components.recommendations import get_storage_recommendations
from frontend.config import (
    CLASS_COLORS,
    FOOD_SAFETY_DISCLAIMER,
    FRESHNESS_CLASSES,
    SUPPORTED_CATEGORIES,
)


# ============================================================================
# 1. CONFIGURATION TESTS
# ============================================================================
def test_config_constants():
    """Verify supported categories and freshness classes match project contract."""
    assert "Fruits" in SUPPORTED_CATEGORIES
    assert "Vegetables" in SUPPORTED_CATEGORIES
    assert "Meat" not in SUPPORTED_CATEGORIES
    assert "Dairy" not in SUPPORTED_CATEGORIES
    assert len(SUPPORTED_CATEGORIES) == 2

    assert FRESHNESS_CLASSES == ("Fresh", "Moderate", "Spoiled")

    # Colors must be mapped for each class
    for cls in FRESHNESS_CLASSES:
        assert cls in CLASS_COLORS
        assert CLASS_COLORS[cls].startswith("#")

    # Safety disclaimer must be present and explicit
    assert "cannot confirm" in FOOD_SAFETY_DISCLAIMER.lower()
    assert "confidence" in FOOD_SAFETY_DISCLAIMER.lower()


def test_clean_ui_no_academic_or_developer_info():
    """Verify that academic, college, and developer references are completely removed from frontend components."""
    from frontend.components.navbar import render_hero_header, render_connectivity_badge
    from frontend.components.modals import render_backend_offline_alert
    from frontend.config import APP_SUBTITLE, get_backend_url
    from unittest.mock import patch

    assert APP_SUBTITLE == "Smart Food Freshness Detection & Spoilage Prevention"
    assert "College" not in APP_SUBTITLE

    # Verify header renders without college / member info
    with patch("streamlit.markdown") as mock_md:
        render_hero_header()
        header_html = mock_md.call_args[0][0]
        assert "FreshCheck AI" in header_html
        assert "Smart Food Freshness Detection & Spoilage Prevention" in header_html
        assert "College" not in header_html
        assert "Mini Project" not in header_html
        assert "Member" not in header_html

    # Verify connectivity badge is user-friendly
    with patch("streamlit.markdown") as mock_md:
        render_connectivity_badge({"status": "healthy"})
        badge_html = mock_md.call_args[0][0]
        assert "Service Operational" in badge_html
        assert "FastAPI" not in badge_html
        assert "Backend Online" not in badge_html

        render_connectivity_badge({"status": "offline"})
        badge_offline_html = mock_md.call_args[0][0]
        assert "Service Offline" in badge_offline_html
        assert "UI Mock Mode" not in badge_offline_html

    # Verify offline alert contains no developer commands or member mentions
    with patch("streamlit.markdown") as mock_md:
        render_backend_offline_alert()
        alert_html = mock_md.call_args[0][0]
        assert "Service Temporarily Unavailable" in alert_html
        assert "Member" not in alert_html
        assert "uvicorn" not in alert_html
        assert "Mock Mode" not in alert_html


# ============================================================================
# 2. API CLIENT TESTS
# ============================================================================
def test_api_client_initialization():
    """Verify API client initializes with default or custom URL."""
    client = FreshCheckAPIClient("http://localhost:8000/")
    assert client.base_url == "http://localhost:8000"

    client.set_base_url("http://192.168.1.100:5000/")
    assert client.base_url == "http://192.168.1.100:5000"


@patch("requests.get")
def test_api_client_health_check_success(mock_get):
    """Test successful health probe."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "application/json"}
    mock_resp.json.return_value = {"service": "FreshCheck AI Backend"}
    mock_get.return_value = mock_resp

    client = FreshCheckAPIClient("http://localhost:8000")
    health = client.check_health()

    assert health["status"] == "healthy"
    assert "latency_ms" in health
    assert health["url"] == "http://localhost:8000"


@patch("requests.get")
def test_api_client_connection_error(mock_get):
    """Verify BackendConnectionError is raised when backend is offline."""
    import requests
    mock_get.side_effect = requests.exceptions.ConnectionError("Connection refused")

    client = FreshCheckAPIClient("http://localhost:8000")
    with pytest.raises(BackendConnectionError) as exc_info:
        client.check_health()
    assert "Could not connect to backend server" in str(exc_info.value)


@patch("requests.get")
def test_api_client_timeout_error(mock_get):
    """Verify BackendTimeoutError is raised when request times out."""
    import requests
    mock_get.side_effect = requests.exceptions.Timeout("Request timed out")

    client = FreshCheckAPIClient("http://localhost:8000")
    with pytest.raises(BackendTimeoutError):
        client.check_health()


@patch("requests.post")
def test_api_client_predict_standard_contract(mock_post):
    """Test successful prediction request conforming to standard contract."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "application/json"}
    mock_resp.json.return_value = {
        "predicted_class": "Fresh",
        "confidence": 0.9412,
        "probabilities": {"Fresh": 0.9412, "Moderate": 0.0450, "Spoiled": 0.0138},
        "category": "Fruits",
        "metadata": {"temperature_celsius": 4.0},
    }
    mock_post.return_value = mock_resp

    client = FreshCheckAPIClient("http://localhost:8000")
    dummy_bytes = b"fake_jpeg_image_data"

    result = client.predict(
        image_bytes=dummy_bytes,
        filename="apple.jpg",
        category="Fruits",
        temperature_celsius=4.0,
    )

    assert result["predicted_class"] == "Fresh"
    assert result["confidence"] == 0.9412
    assert result["category"] == "Fruits"
    assert result["probabilities"]["Fresh"] == 0.9412


@patch("requests.post")
def test_api_client_predict_nested_backward_compatibility(mock_post):
    """Test backward compatibility when backend returns nested 'prediction' object."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "application/json"}
    mock_resp.json.return_value = {
        "prediction": {
            "predicted_class": "Moderate",
            "confidence": 0.82,
            "probabilities": {"Fresh": 0.10, "Moderate": 0.82, "Spoiled": 0.08},
            "category": "Vegetables",
        }
    }
    mock_post.return_value = mock_resp

    client = FreshCheckAPIClient("http://localhost:8000")
    result = client.predict(
        image_bytes=b"fake_bytes",
        filename="broccoli.png",
        category="Vegetables",
    )

    assert result["predicted_class"] == "Moderate"
    assert result["confidence"] == 0.82
    assert result["category"] == "Vegetables"


@patch("requests.post")
def test_api_client_predict_server_error(mock_post):
    """Test 422/500 API error propagation."""
    mock_resp = MagicMock()
    mock_resp.status_code = 422
    mock_resp.json.return_value = {"detail": "Invalid image payload"}
    mock_post.return_value = mock_resp

    client = FreshCheckAPIClient("http://localhost:8000")
    with pytest.raises(BackendAPIError) as exc_info:
        client.predict(b"bad_bytes", "bad.jpg", "Fruits")

    assert exc_info.value.status_code == 422
    assert "Invalid image payload" in exc_info.value.detail


# ============================================================================
# 3. MOCK CLIENT TESTS (ISOLATED UI DEV MODE)
# ============================================================================
def test_mock_client_behavior():
    """Verify mock client provides valid contracts with explicit mock tag."""
    mock_client = MockFreshCheckClient()

    health = mock_client.check_health()
    assert health["status"] == "mock_mode"
    assert health["_is_mock"] is True

    history = mock_client.get_history()
    assert len(history) >= 5
    assert all(item.get("_is_mock") is True for item in history)

    prediction = mock_client.predict(
        image_bytes=b"dummy",
        filename="sample.jpg",
        category="Vegetables",
        temperature_celsius=3.5,
    )
    assert prediction["predicted_class"] in FRESHNESS_CLASSES
    assert prediction["_is_mock"] is True
    assert prediction["category"] == "Vegetables"

    # History should have received new prediction at index 0
    updated_history = mock_client.get_history()
    assert len(updated_history) == len(history) + 1
    assert updated_history[0]["category"] == "Vegetables"

    # Clear history
    clear_res = mock_client.clear_history()
    assert clear_res["status"] == "success"
    assert len(mock_client.get_history()) == 0


def test_category_restriction_and_validation():
    """Verify that only Fruits and Vegetables are accepted and unsupported categories are rejected."""
    from frontend.config import SUPPORTED_CATEGORIES, is_supported_category

    # Validation function tests
    assert is_supported_category("Fruits") is True
    assert is_supported_category("Vegetables") is True
    assert is_supported_category("Meat") is False
    assert is_supported_category("Dairy") is False
    assert is_supported_category("Seafood") is False
    assert is_supported_category("Poultry") is False
    assert is_supported_category("") is False

    mock_client = MockFreshCheckClient()

    # Valid categories must succeed
    res_fruit = mock_client.predict(b"dummy", "apple.jpg", "Fruits")
    assert res_fruit["category"] == "Fruits"

    res_veg = mock_client.predict(b"dummy", "carrot.jpg", "Vegetables")
    assert res_veg["category"] == "Vegetables"

    # Unsupported categories must be rejected with ValueError
    with pytest.raises(ValueError) as exc_meat:
        mock_client.predict(b"dummy", "steak.jpg", "Meat")
    assert "Unsupported food category 'Meat'" in str(exc_meat.value)

    with pytest.raises(ValueError) as exc_dairy:
        mock_client.predict(b"dummy", "cheese.jpg", "Dairy")
    assert "Unsupported food category 'Dairy'" in str(exc_dairy.value)

    with pytest.raises(ValueError) as exc_arbitrary:
        mock_client.predict(b"dummy", "unknown.jpg", "Seafood")
    assert "Unsupported food category 'Seafood'" in str(exc_arbitrary.value)


def test_category_distribution_handles_legacy_records():
    """Verify category donut chart gracefully renders legacy records alongside supported categories."""
    mixed_history = [
        {"category": "Fruits", "predicted_class": "Fresh", "confidence": 0.95},
        {"category": "Vegetables", "predicted_class": "Moderate", "confidence": 0.82},
        {"category": "Meat", "predicted_class": "Spoiled", "confidence": 0.96},
        {"category": "Dairy", "predicted_class": "Fresh", "confidence": 0.91},
    ]
    fig = create_category_distribution_chart(mixed_history)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0



# ============================================================================
# 4. PLOTLY VISUALIZATIONS TESTS
# ============================================================================
def test_create_confidence_gauge():
    """Test confidence gauge generation."""
    fig = create_confidence_gauge(0.942, "Fresh")
    assert isinstance(fig, go.Figure)
    assert fig.data[0].type == "indicator"
    assert fig.data[0].value == 94.2


def test_create_probability_bar_chart():
    """Test horizontal probability bar chart."""
    probs = {"Fresh": 0.90, "Moderate": 0.08, "Spoiled": 0.02}
    fig = create_probability_bar_chart(probs)
    assert isinstance(fig, go.Figure)
    assert fig.data[0].type == "bar"
    assert len(fig.data[0].x) == 3


def test_create_category_distribution_chart():
    """Test donut chart for categories."""
    # With data
    history = [
        {"category": "Fruits", "predicted_class": "Fresh"},
        {"category": "Vegetables", "predicted_class": "Moderate"},
        {"category": "Fruits", "predicted_class": "Fresh"},
    ]
    fig = create_category_distribution_chart(history)
    assert isinstance(fig, go.Figure)

    # Empty data
    empty_fig = create_category_distribution_chart([])
    assert isinstance(empty_fig, go.Figure)


def test_create_freshness_donut_chart():
    """Test donut chart for freshness classes."""
    history = [
        {"category": "Meat", "predicted_class": "Fresh"},
        {"category": "Meat", "predicted_class": "Spoiled"},
    ]
    fig = create_freshness_donut_chart(history)
    assert isinstance(fig, go.Figure)

    # Empty data
    empty_fig = create_freshness_donut_chart([])
    assert isinstance(empty_fig, go.Figure)


def test_create_timeline_chart():
    """Test timeline scatter chart."""
    history = [
        {"timestamp": "2026-11-23T10:00:00Z", "category": "Fruits", "predicted_class": "Fresh", "confidence": 0.95},
        {"timestamp": "2026-11-23T11:00:00Z", "category": "Dairy", "predicted_class": "Moderate", "confidence": 0.80},
    ]
    fig = create_timeline_chart(history)
    assert isinstance(fig, go.Figure)


# ============================================================================
# 5. RECOMMENDATIONS TESTS
# ============================================================================
def test_storage_recommendations():
    """Verify category-specific recommendations and temperature alerts."""
    # Fresh Fruit
    res_fruit = get_storage_recommendations("Fruits", "Fresh", temperature_celsius=3.0)
    assert res_fruit["category"] == "Fruits"
    assert len(res_fruit["action_items"]) > 0
    assert res_fruit["temperature_alert"] is None

    # Fresh Fruit with High Ambient Temperature Alert
    res_fruit_hot = get_storage_recommendations("Fruits", "Fresh", temperature_celsius=28.0)
    assert res_fruit_hot["temperature_alert"] is not None
    assert "High Ambient Temperature" in res_fruit_hot["temperature_alert"]

    # Vegetables with Freezing Risk
    res_veg_freeze = get_storage_recommendations("Vegetables", "Fresh", temperature_celsius=-2.0)
    assert res_veg_freeze["temperature_alert"] is not None
    assert "Freezing Risk" in res_veg_freeze["temperature_alert"]

    # Spoiled item advice
    res_spoiled = get_storage_recommendations("Vegetables", "Spoiled")
    assert any("DO NOT CONSUME" in item for item in res_spoiled["action_items"])

    # Legacy Meat in Danger Zone temperature (fallback compatibility)
    res_meat = get_storage_recommendations("Meat", "Fresh", temperature_celsius=15.0)
    assert res_meat["temperature_alert"] is not None
    assert "Danger Zone" in res_meat["temperature_alert"]


# ============================================================================
# 6. AUTHENTICATION & SESSION TESTS
# ============================================================================
def test_validate_email():
    """Verify email format validation."""
    from frontend.auth_utils import validate_email

    # Valid emails
    valid_emails = [
        "user@freshcheck.ai",
        "alex.morgan@domain.com",
        "chef_123@sub.college.edu",
    ]
    for email in valid_emails:
        ok, err = validate_email(email)
        assert ok is True
        assert err == ""

    # Invalid emails
    invalid_emails = [
        "",
        "   ",
        "plainaddress",
        "@missingusername.com",
        "missingatsign.com",
        "user@.com",
    ]
    for email in invalid_emails:
        ok, err = validate_email(email)
        assert ok is False
        assert len(err) > 0


def test_validate_password():
    """Verify password complexity and match validation."""
    from frontend.auth_utils import validate_password

    # Valid passwords
    ok, err = validate_password("SecurePass123", "SecurePass123")
    assert ok is True
    assert err == ""

    # Too short (< 8 chars)
    ok, err = validate_password("Pass1", "Pass1")
    assert ok is False
    assert "8 characters" in err

    # Missing digits
    ok, err = validate_password("PasswordOnly", "PasswordOnly")
    assert ok is False
    assert "number" in err

    # Missing letters
    ok, err = validate_password("123456789", "123456789")
    assert ok is False
    assert "letter" in err

    # Password mismatch
    ok, err = validate_password("SecurePass123", "DifferentPass456")
    assert ok is False
    assert "do not match" in err


def test_auth_session_helpers():
    """Verify auth state manipulation in session state."""
    from frontend.auth_utils import (
        clear_auth_session,
        get_auth_token,
        get_current_user,
        is_authenticated,
        set_auth_session,
    )
    import streamlit as st

    # Initially clear
    clear_auth_session()
    assert is_authenticated() is False
    assert get_current_user() is None
    assert get_auth_token() is None

    # Set session
    dummy_token = "jwt_test_token_xyz"
    dummy_user = {"id": "usr_999", "name": "Test User", "email": "test@freshcheck.ai"}
    set_auth_session(dummy_token, dummy_user)

    assert is_authenticated() is True
    assert get_auth_token() == dummy_token
    assert get_current_user() == dummy_user

    # Clear session
    clear_auth_session()
    assert is_authenticated() is False
    assert get_auth_token() is None
    assert get_current_user() is None


# ============================================================================
# 7. THEME ENGINE & VISUAL IDENTITY TESTS
# ============================================================================
def test_theme_toggle_and_palettes():
    """Verify theme switcher, palettes, and brand logo generator."""
    from frontend.theme import (
        THEMES,
        get_brand_logo_html,
        get_current_theme,
        get_theme_css,
        get_theme_palette,
        toggle_theme,
    )
    import streamlit as st

    st.session_state["theme"] = "dark"
    assert get_current_theme() == "dark"

    palette_dark = get_theme_palette("dark")
    assert palette_dark["bg_canvas"] == "#0B1220"
    assert palette_dark["accent_primary"] == "#10B981"

    toggle_theme()
    assert get_current_theme() == "light"

    palette_light = get_theme_palette("light")
    assert palette_light["bg_canvas"] == "#F8FAFC"
    assert palette_light["accent_primary"] == "#10B981"

    # Brand logo verification
    logo_html = get_brand_logo_html(size_rem=1.5, show_tagline=True)
    assert "FreshCheck" in logo_html
    assert "AI" in logo_html
    assert "#10B981" in logo_html

    # Theme CSS generation
    css_dark = get_theme_css("dark")
    assert "#0B1220" in css_dark
    assert "<style>" in css_dark

    css_light = get_theme_css("light")
    assert "#F8FAFC" in css_light


def test_theme_aware_plotly_charts():
    """Verify Plotly charts adapt to both light and dark theme configurations."""
    dummy_history = [
        {"timestamp": "2026-11-25T10:00:00Z", "category": "Fruits", "predicted_class": "Fresh", "confidence": 0.95},
        {"timestamp": "2026-11-25T11:00:00Z", "category": "Dairy", "predicted_class": "Spoiled", "confidence": 0.88},
    ]

    for theme in ("dark", "light"):
        gauge_fig = create_confidence_gauge(0.92, "Fresh", theme_name=theme)
        assert isinstance(gauge_fig, go.Figure)

        bar_fig = create_probability_bar_chart(
            {"Fresh": 0.85, "Moderate": 0.10, "Spoiled": 0.05},
            theme_name=theme,
        )
        assert isinstance(bar_fig, go.Figure)

        cat_fig = create_category_distribution_chart(dummy_history, theme_name=theme)
        assert isinstance(cat_fig, go.Figure)

        donut_fig = create_freshness_donut_chart(dummy_history, theme_name=theme)
        assert isinstance(donut_fig, go.Figure)

        timeline_fig = create_timeline_chart(dummy_history, theme_name=theme)
        assert isinstance(timeline_fig, go.Figure)


# ============================================================================
# 8. AUTHENTICATION API INTEGRATION TESTS
# ============================================================================
def test_auth_api_client_flow():
    """Verify signup, login, get_me, and logout contract on client."""
    mock_client = MockFreshCheckClient()

    # Signup
    signup_res = mock_client.signup(
        full_name="Morgan Stanley",
        email="morgan@example.com",
        password="Password123",
    )
    assert signup_res["status"] == "success"
    assert "access_token" in signup_res
    assert signup_res["user"]["email"] == "morgan@example.com"
    token = signup_res["access_token"]

    # Login
    login_res = mock_client.login(
        email="morgan@example.com",
        password="Password123",
    )
    assert login_res["status"] == "success"
    assert "access_token" in login_res

    # Get Me
    me_res = mock_client.get_me(token=token)
    assert me_res["email"] == "morgan@example.com"

    # Logout
    logout_res = mock_client.logout(token=token)
    assert logout_res["status"] == "success"

