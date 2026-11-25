"""Application Configuration for FreshCheck AI Frontend.

Centralizes application constants, classifications, category definitions,
environmental parameters, and backend resolution.
"""

import os
from typing import Dict, List, Tuple


def get_backend_url() -> str:
    """Retrieve backend URL from environment variables or Streamlit secrets.

    Returns:
        str: Configured backend URL (defaults to http://localhost:8000).
    """
    url = os.getenv("BACKEND_URL")
    if not url:
        try:
            import streamlit as st
            if hasattr(st, "secrets") and "BACKEND_URL" in st.secrets:
                url = st.secrets["BACKEND_URL"]
        except BaseException:
            pass
    return (url or "http://localhost:8000").rstrip("/")


# App Information
APP_NAME = "FreshCheck AI"
APP_SUBTITLE = "Smart Food Freshness Detection & Spoilage Prevention"
APP_VERSION = "1.0.0"
APP_ICON = "🥗"

# Backend Configuration (Environment / Secrets)
DEFAULT_BACKEND_URL = get_backend_url()
REQUEST_TIMEOUT_SECONDS = 15

# API Endpoints
API_HEALTH_ENDPOINT = "/health"
API_PREDICT_ENDPOINT = "/predict"
API_HISTORY_ENDPOINT = "/history"
API_CLEAR_HISTORY_ENDPOINT = "/history"

# Authentication Endpoints
API_AUTH_SIGNUP = "/auth/signup"
API_AUTH_LOGIN = "/auth/login"
API_AUTH_ME = "/auth/me"
API_AUTH_LOGOUT = "/auth/logout"
API_AUTH_FORGOT_PASSWORD = "/auth/forgot-password"

# Food Categories (Restricted exclusively to Produce)
SUPPORTED_CATEGORIES: List[str] = [
    "Fruits",
    "Vegetables",
]

# Display Icons for Supported & Legacy Historical Categories
CATEGORY_ICONS: Dict[str, str] = {
    "Fruits": "🍎",
    "Vegetables": "🥦",
    "Meat": "🥩",       # Legacy record support
    "Dairy": "🧀",      # Legacy record support
}

# Supported Produce Items (Reference for UI guides & taxonomy)
SUPPORTED_PRODUCE_ITEMS: Dict[str, List[str]] = {
    "Fruits": [
        "Apple",
        "Banana",
        "Mango",
        "Orange",
        "Other supported fruits",
    ],
    "Vegetables": [
        "Tomato",
        "Potato",
        "Onion",
        "Cucumber",
        "Other supported vegetables",
    ],
}


def is_supported_category(category: str) -> bool:
    """Check if a category is currently supported by FreshCheck AI."""
    return category in SUPPORTED_CATEGORIES

# Freshness Classes (Strict Order)
FRESHNESS_CLASSES: Tuple[str, str, str] = ("Fresh", "Moderate", "Spoiled")

# Freshness Palette & Visual Indicators
CLASS_COLORS: Dict[str, str] = {
    "Fresh": "#10B981",     # Vibrant Emerald Green
    "Moderate": "#F59E0B",  # Warning Amber
    "Spoiled": "#EF4444",   # Critical Crimson Red
}

CLASS_BG_COLORS: Dict[str, str] = {
    "Fresh": "#ECFDF5",
    "Moderate": "#FFFBEB",
    "Spoiled": "#FEF2F2",
}

CLASS_BORDER_COLORS: Dict[str, str] = {
    "Fresh": "#A7F3D0",
    "Moderate": "#FDE68A",
    "Spoiled": "#FECACA",
}

CLASS_BADGE_TEXT_COLORS: Dict[str, str] = {
    "Fresh": "#065F46",
    "Moderate": "#92400E",
    "Spoiled": "#991B1B",
}

CLASS_ICONS: Dict[str, str] = {
    "Fresh": "🟢",
    "Moderate": "🟡",
    "Spoiled": "🔴",
}

# Supported Storage Conditions
STORAGE_CONDITIONS: List[str] = [
    "Refrigerated",
    "Room Temperature",
    "Frozen",
    "Cool & Dry",
    "Pantry",
    "Controlled Atmosphere",
]

# Supported Image Formats
ALLOWED_IMAGE_EXTENSIONS: List[str] = ["jpg", "jpeg", "png", "webp"]
MAX_IMAGE_SIZE_MB = 20

# UI Theme Color Palette (Neutral + Green Accent)
PALETTE = {
    "primary": "#10B981",
    "primary_dark": "#059669",
    "primary_light": "#D1FAE5",
    "bg_main": "#F8FAFC",
    "card_bg": "#FFFFFF",
    "border_light": "#E2E8F0",
    "text_dark": "#0F172A",
    "text_muted": "#64748B",
    "text_body": "#334155",
}

# Explicit Food Safety Disclaimer
FOOD_SAFETY_DISCLAIMER = (
    "⚠️ **Important Food Safety Disclaimer**: FreshCheck AI provides optical classifications "
    "based strictly on computer vision image analysis. Image-based predictions cannot confirm food safety "
    "or detect internal bacteria, pathogens (e.g., Salmonella, E. coli), chemical toxins, or microbial contamination. "
    "Confidence scores reflect visual machine learning model certainty, NOT food safety probability. "
    "Always inspect smell, texture, storage history, and expiration dates before consuming food."
)

__all__ = [
    "get_backend_url",
    "DEFAULT_BACKEND_URL",
    "REQUEST_TIMEOUT_SECONDS",
    "API_HEALTH_ENDPOINT",
    "API_PREDICT_ENDPOINT",
    "API_HISTORY_ENDPOINT",
    "API_CLEAR_HISTORY_ENDPOINT",
    "API_AUTH_SIGNUP",
    "API_AUTH_LOGIN",
    "API_AUTH_ME",
    "API_AUTH_LOGOUT",
    "API_AUTH_FORGOT_PASSWORD",
    "SUPPORTED_CATEGORIES",
    "SUPPORTED_PRODUCE_ITEMS",
    "is_supported_category",
    "CATEGORY_ICONS",
    "FRESHNESS_CLASSES",
    "CLASS_COLORS",
    "CLASS_BG_COLORS",
    "CLASS_BORDER_COLORS",
    "CLASS_BADGE_TEXT_COLORS",
    "CLASS_ICONS",
    "STORAGE_CONDITIONS",
    "ALLOWED_IMAGE_EXTENSIONS",
    "MAX_IMAGE_SIZE_MB",
    "PALETTE",
    "APP_NAME",
    "APP_SUBTITLE",
    "APP_VERSION",
    "APP_ICON",
    "FOOD_SAFETY_DISCLAIMER",
]
