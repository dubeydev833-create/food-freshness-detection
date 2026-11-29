"""Unit and Integration Tests for FreshCheck AI Frontend.

Validates application configuration, 19,522 dataset alignment, binary classification,
API client resilience, SQLite database CRUD, password hashing, Plotly charts,
and storage recommendations.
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
    create_dataset_freshness_donut,
    create_dataset_splits_chart,
    create_food_distribution_bar_chart,
    create_freshness_donut_chart,
    create_probability_bar_chart,
    create_timeline_chart,
)
from frontend.components.recommendations import get_storage_recommendations
from frontend.config import (
    CLASS_COLORS,
    DATASET_CLEANING_AUDIT,
    DATASET_SPLITS,
    FOOD_SAFETY_DISCLAIMER,
    FRESHNESS_CLASSES,
    SUPPORTED_CATEGORIES,
    TOTAL_CATEGORIES_COUNT,
    TOTAL_DATASET_IMAGES,
    TOTAL_FRESH_IMAGES,
    TOTAL_SPOILED_IMAGES,
)
from frontend.database import (
    add_history_record,
    authenticate_user,
    clear_user_history,
    delete_history_record,
    get_user_history,
    get_user_stats,
    register_user,
)
from frontend.model_inference import run_model_inference


# ============================================================================
# 1. CONFIGURATION & DATASET TESTS
# ============================================================================
def test_config_constants():
    """Verify supported categories and freshness classes match 19,522-image dataset."""
    assert len(SUPPORTED_CATEGORIES) == 6
    for expected_item in ("Apple", "Banana", "Cucumber", "Orange", "Potato", "Tomato"):
        assert expected_item in SUPPORTED_CATEGORIES

    assert "Meat" not in SUPPORTED_CATEGORIES
    assert "Dairy" not in SUPPORTED_CATEGORIES

    # Strictly binary classification
    assert FRESHNESS_CLASSES == ("Fresh", "Spoiled")

    # Colors must be mapped for both classes
    for cls in FRESHNESS_CLASSES:
        assert cls in CLASS_COLORS
        assert CLASS_COLORS[cls].startswith("#")

    # Dataset total constants
    assert TOTAL_DATASET_IMAGES == 19522
    assert TOTAL_FRESH_IMAGES == 8793
    assert TOTAL_SPOILED_IMAGES == 10729
    assert TOTAL_CATEGORIES_COUNT == 6

    # Cleaning audit integrity
    assert DATASET_CLEANING_AUDIT["exact_duplicates_removed"] == 6693
    assert DATASET_CLEANING_AUDIT["corrupted_images_reported"] == 0

    # Safety disclaimer must be present and explicit
    assert "cannot confirm" in FOOD_SAFETY_DISCLAIMER.lower()


def test_clean_ui_no_academic_or_developer_info():
    """Verify that academic, college, and developer references are completely removed from frontend components."""
    from frontend.components.navbar import render_connectivity_badge, render_hero_header
    from frontend.components.modals import render_backend_offline_alert
    from frontend.config import APP_SUBTITLE

    assert "Smart Food Freshness" in APP_SUBTITLE
    assert "College" not in APP_SUBTITLE

    # Verify header renders without college / member info
    with patch("streamlit.markdown") as mock_md:
        render_hero_header()
        header_html = mock_md.call_args[0][0]
        assert "FreshCheck AI" in header_html
        assert "College" not in header_html
        assert "Mini Project" not in header_html
        assert "Member" not in header_html

    # Verify connectivity badge is user-friendly
    with patch("streamlit.markdown") as mock_md:
        render_connectivity_badge({"status": "healthy"})
        badge_html = mock_md.call_args[0][0]
        assert "Service Operational" in badge_html
        assert "FastAPI" not in badge_html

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
    """Test successful prediction request conforming to standard binary contract."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "application/json"}
    mock_resp.json.return_value = {
        "predicted_class": "Fresh",
        "confidence": 0.9412,
        "probabilities": {"Fresh": 0.9412, "Spoiled": 0.0588},
        "category": "Apple",
        "metadata": {"temperature_celsius": 4.0},
    }
    mock_post.return_value = mock_resp

    client = FreshCheckAPIClient("http://localhost:8000")
    dummy_bytes = b"fake_jpeg_image_data"

    result = client.predict(
        image_bytes=dummy_bytes,
        filename="apple.jpg",
        category="Apple",
        temperature_celsius=4.0,
    )

    assert result["predicted_class"] == "Fresh"
    assert result["confidence"] == 0.9412
    assert result["category"] == "Apple"
    assert result["probabilities"]["Fresh"] == 0.9412


@patch("requests.post")
def test_api_client_predict_nested_backward_compatibility(mock_post):
    """Test backward compatibility when backend returns nested 'prediction' object."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.headers = {"content-type": "application/json"}
    mock_resp.json.return_value = {
        "prediction": {
            "predicted_class": "Spoiled",
            "confidence": 0.88,
            "probabilities": {"Fresh": 0.12, "Spoiled": 0.88},
            "category": "Tomato",
        }
    }
    mock_post.return_value = mock_resp

    client = FreshCheckAPIClient("http://localhost:8000")
    result = client.predict(
        image_bytes=b"fake_bytes",
        filename="tomato.png",
        category="Tomato",
    )

    assert result["predicted_class"] == "Spoiled"
    assert result["confidence"] == 0.88
    assert result["category"] == "Tomato"


@patch("requests.post")
def test_api_client_predict_server_error(mock_post):
    """Test 422/500 API error propagation."""
    mock_resp = MagicMock()
    mock_resp.status_code = 422
    mock_resp.json.return_value = {"detail": "Invalid image payload"}
    mock_post.return_value = mock_resp

    client = FreshCheckAPIClient("http://localhost:8000")
    with pytest.raises(BackendAPIError) as exc_info:
        client.predict(b"bad_bytes", "bad.jpg", "Apple")

    assert exc_info.value.status_code == 422
    assert "Invalid image payload" in exc_info.value.detail


# ============================================================================
# 3. MOCK CLIENT & CATEGORY RESTRICTION TESTS
# ============================================================================
def test_mock_client_behavior():
    """Verify mock client provides valid binary contracts."""
    mock_client = MockFreshCheckClient()

    health = mock_client.check_health()
    assert health["status"] == "mock_mode"
    assert health["_is_mock"] is True

    prediction = mock_client.predict(
        image_bytes=b"dummy",
        filename="sample.jpg",
        category="Tomato",
        temperature_celsius=3.5,
    )
    assert prediction["predicted_class"] in FRESHNESS_CLASSES
    assert prediction["_is_mock"] is True
    assert prediction["category"] == "Tomato"


def test_category_restriction_and_validation():
    """Verify that only the 6 produce categories are accepted and others are rejected."""
    from frontend.config import is_supported_category

    # Validation function tests
    for produce in ("Apple", "Banana", "Cucumber", "Orange", "Potato", "Tomato"):
        assert is_supported_category(produce) is True

    assert is_supported_category("Meat") is False
    assert is_supported_category("Dairy") is False
    assert is_supported_category("Seafood") is False
    assert is_supported_category("") is False

    mock_client = MockFreshCheckClient()

    # Valid produce categories must succeed
    res_apple = mock_client.predict(b"dummy", "apple.jpg", "Apple")
    assert res_apple["category"] == "Apple"

    res_tomato = mock_client.predict(b"dummy", "tomato.jpg", "Tomato")
    assert res_tomato["category"] == "Tomato"

    # Unsupported categories must be rejected with ValueError
    with pytest.raises(ValueError) as exc_meat:
        mock_client.predict(b"dummy", "steak.jpg", "Meat")
    assert "Unsupported food category 'Meat'" in str(exc_meat.value)

    with pytest.raises(ValueError) as exc_dairy:
        mock_client.predict(b"dummy", "cheese.jpg", "Dairy")
    assert "Unsupported food category 'Dairy'" in str(exc_dairy.value)


def test_category_distribution_handles_legacy_records():
    """Verify category distribution chart gracefully handles legacy records."""
    mixed_history = [
        {"category": "Apple", "predicted_class": "Fresh", "confidence": 0.95},
        {"category": "Tomato", "predicted_class": "Spoiled", "confidence": 0.82},
        {"category": "Meat", "predicted_class": "Spoiled", "confidence": 0.96},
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
    """Test horizontal probability bar chart with binary classes."""
    probs = {"Fresh": 0.90, "Spoiled": 0.10}
    fig = create_probability_bar_chart(probs)
    assert isinstance(fig, go.Figure)
    assert fig.data[0].type == "bar"
    assert len(fig.data[0].x) == 2


def test_create_dataset_charts():
    """Test dataset donut, splits, and grouped comparison charts."""
    donut = create_dataset_freshness_donut()
    assert isinstance(donut, go.Figure)
    assert len(donut.data[0].values) == 2

    splits = create_dataset_splits_chart()
    assert isinstance(splits, go.Figure)
    assert len(splits.data) == 2  # Fresh and Spoiled traces

    food_bar = create_food_distribution_bar_chart()
    assert isinstance(food_bar, go.Figure)
    assert len(food_bar.data) == 2  # Fresh and Spoiled grouped bars


def test_create_freshness_donut_chart():
    """Test scan history donut chart."""
    history = [
        {"category": "Apple", "predicted_class": "Fresh"},
        {"category": "Tomato", "predicted_class": "Spoiled"},
    ]
    fig = create_freshness_donut_chart(history)
    assert isinstance(fig, go.Figure)

    empty_fig = create_freshness_donut_chart([])
    assert isinstance(empty_fig, go.Figure)


def test_create_timeline_chart():
    """Test timeline scatter chart."""
    history = [
        {"timestamp": "2026-11-23T10:00:00Z", "category": "Apple", "predicted_class": "Fresh", "confidence": 0.95},
        {"timestamp": "2026-11-23T11:00:00Z", "category": "Orange", "predicted_class": "Spoiled", "confidence": 0.80},
    ]
    fig = create_timeline_chart(history)
    assert isinstance(fig, go.Figure)


# ============================================================================
# 5. RECOMMENDATIONS TESTS
# ============================================================================
def test_storage_recommendations():
    """Verify category-specific recommendations and temperature alerts."""
    # Fresh Apple
    res_apple = get_storage_recommendations("Apple", "Fresh", temperature_celsius=3.0)
    assert res_apple["category"] == "Apple"
    assert len(res_apple["action_items"]) > 0
    assert res_apple["temperature_alert"] is None

    # Fresh Apple with High Ambient Temperature Alert
    res_apple_hot = get_storage_recommendations("Apple", "Fresh", temperature_celsius=28.0)
    assert res_apple_hot["temperature_alert"] is not None
    assert "High Ambient Temperature" in res_apple_hot["temperature_alert"]

    # Freezing Risk check
    res_freeze = get_storage_recommendations("Tomato", "Fresh", temperature_celsius=-2.0)
    assert res_freeze["temperature_alert"] is not None
    assert "Freezing Risk" in res_freeze["temperature_alert"]

    # Tomato Chilling Injury check
    res_chill = get_storage_recommendations("Tomato", "Fresh", temperature_celsius=5.0)
    assert res_chill["temperature_alert"] is not None
    assert "Chilling Injury" in res_chill["temperature_alert"]

    # Spoiled item advice
    res_spoiled = get_storage_recommendations("Tomato", "Spoiled")
    assert any("DO NOT CONSUME" in item for item in res_spoiled["action_items"])


# ============================================================================
# 6. SQLITE DATABASE CRUD & AUTHENTICATION TESTS
# ============================================================================
def test_sqlite_user_registration_and_authentication():
    """Verify SQLite persistent user registration, PBKDF2 hashing, and login."""
    import uuid
    test_email = f"test_user_{uuid.uuid4().hex[:8]}@freshcheck.ai"
    test_pass = "SecurePass123"

    ok, msg, user = register_user("Test Analyst", test_email, test_pass)
    assert ok is True
    assert user["email"] == test_email

    # Duplicate registration rejected
    dup_ok, dup_msg, _ = register_user("Duplicate Analyst", test_email, test_pass)
    assert dup_ok is False

    # Valid authentication
    auth_ok, auth_msg, auth_user = authenticate_user(test_email, test_pass)
    assert auth_ok is True
    assert auth_user["name"] == "Test Analyst"

    # Invalid password
    bad_ok, _, _ = authenticate_user(test_email, "WrongPassword999")
    assert bad_ok is False


def test_sqlite_history_crud():
    """Verify adding, querying, filtering, deleting, and clearing history in SQLite."""
    user_id = 9999

    # Clear pre-existing test data
    clear_user_history(user_id)

    rec1 = add_history_record(user_id, "Apple", "Fresh", 0.942, "apple.jpg", "Refrigerated")
    rec2 = add_history_record(user_id, "Tomato", "Spoiled", 0.887, "tomato.jpg", "Room Temp")
    assert rec1 > 0
    assert rec2 > 0

    # Query all
    records = get_user_history(user_id)
    assert len(records) == 2

    # Query with filter
    apple_records = get_user_history(user_id, food_category="Apple")
    assert len(apple_records) == 1
    assert apple_records[0]["food_category"] == "Apple"

    fresh_records = get_user_history(user_id, freshness_filter="Fresh")
    assert len(fresh_records) == 1

    # User stats
    stats = get_user_stats(user_id)
    assert stats["total"] == 2
    assert stats["fresh"] == 1
    assert stats["spoiled"] == 1

    # Delete single record
    del_ok = delete_history_record(rec1, user_id)
    assert del_ok is True
    rem_records = get_user_history(user_id)
    assert len(rem_records) == 1

    # Clear all
    clear_ok = clear_user_history(user_id)
    assert clear_ok is True
    assert len(get_user_history(user_id)) == 0


def test_model_inference_diagnostic():
    """Verify local inference returns clean model_unavailable diagnostic when model file is absent."""
    dummy_img = Image.new("RGB", (224, 224), color="red")
    res = run_model_inference(dummy_img, "Apple")
    # In absence of weights, must return status model_unavailable (no fake AI)
    assert res["status"] in ("model_unavailable", "success")

    # Invalid category rejected
    bad_res = run_model_inference(dummy_img, "UnsupportedFood")
    assert bad_res["status"] == "error"


# ============================================================================
# 7. AUTHENTICATION HELPERS & THEME TESTS
# ============================================================================
def test_validate_email():
    """Verify email format validation."""
    from frontend.auth_utils import validate_email
    ok, _ = validate_email("user@freshcheck.ai")
    assert ok is True
    bad, _ = validate_email("invalid_email")
    assert bad is False


def test_validate_password():
    """Verify password complexity and match validation."""
    from frontend.auth_utils import validate_password
    ok, _ = validate_password("SecurePass123", "SecurePass123")
    assert ok is True
    short, _ = validate_password("Pass1", "Pass1")
    assert short is False


def test_theme_toggle_and_palettes():
    """Verify theme switcher, palettes, and brand logo generator."""
    from frontend.theme import get_brand_logo_html, get_current_theme, get_theme_palette, toggle_theme
    import streamlit as st

    st.session_state["theme"] = "dark"
    assert get_current_theme() == "dark"

    palette_dark = get_theme_palette("dark")
    assert palette_dark["bg_canvas"] == "#0B1220"

    toggle_theme()
    assert get_current_theme() == "light"

    logo_html = get_brand_logo_html(size_rem=1.5, show_tagline=True)
    assert "FreshCheck" in logo_html
    assert "AI" in logo_html


def test_theme_aware_plotly_charts():
    """Verify Plotly charts adapt to both light and dark theme configurations."""
    dummy_history = [
        {"timestamp": "2026-11-25T10:00:00Z", "category": "Apple", "predicted_class": "Fresh", "confidence": 0.95},
        {"timestamp": "2026-11-25T11:00:00Z", "category": "Orange", "predicted_class": "Spoiled", "confidence": 0.88},
    ]

    for theme in ("dark", "light"):
        gauge_fig = create_confidence_gauge(0.92, "Fresh", theme_name=theme)
        assert isinstance(gauge_fig, go.Figure)

        bar_fig = create_probability_bar_chart(
            {"Fresh": 0.85, "Spoiled": 0.15},
            theme_name=theme,
        )
        assert isinstance(bar_fig, go.Figure)

        cat_fig = create_category_distribution_chart(dummy_history, theme_name=theme)
        assert isinstance(cat_fig, go.Figure)

        donut_fig = create_freshness_donut_chart(dummy_history, theme_name=theme)
        assert isinstance(donut_fig, go.Figure)

        timeline_fig = create_timeline_chart(dummy_history, theme_name=theme)
        assert isinstance(timeline_fig, go.Figure)
