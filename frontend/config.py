"""Application Configuration for FreshCheck AI.

Centralizes dataset metrics, binary freshness classifications,
supported categories (Apple, Banana, Cucumber, Orange, Potato, Tomato),
environmental parameters, and design tokens.
"""

import os
from typing import Any, Dict, List, Tuple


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
APP_VERSION = "2.0.0"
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

# ============================================================================
# 1. ACTUAL MACHINE LEARNING DATASET METRICS (19,522 Images)
# ============================================================================
TOTAL_DATASET_IMAGES: int = 19522
TOTAL_FRESH_IMAGES: int = 8793
TOTAL_SPOILED_IMAGES: int = 10729
TOTAL_CATEGORIES_COUNT: int = 6

# Supported Food Categories (Strictly limited to 6 produce items)
SUPPORTED_CATEGORIES: Tuple[str, ...] = (
    "Apple",
    "Banana",
    "Cucumber",
    "Orange",
    "Potato",
    "Tomato",
)

# Category Icons Mapping
CATEGORY_ICONS: Dict[str, str] = {
    "Apple": "🍎",
    "Banana": "🍌",
    "Cucumber": "🥒",
    "Orange": "🍊",
    "Potato": "🥔",
    "Tomato": "🍅",
    # Backward compatibility fallbacks
    "Fruits": "🍎",
    "Vegetables": "🥦",
}

# Detailed Distribution per Food Category
CATEGORY_METRICS: Dict[str, Dict[str, Any]] = {
    "Apple": {
        "icon": "🍎",
        "type": "Fruit",
        "fresh": 2088,
        "spoiled": 2943,
        "total": 5031,
        "fresh_pct": 41.5,
        "spoiled_pct": 58.5,
        "description": "Evaluates epidermal firmness, skin discoloration, bruising, and fungal rot.",
    },
    "Banana": {
        "icon": "🍌",
        "type": "Fruit",
        "fresh": 1962,
        "spoiled": 2754,
        "total": 4716,
        "fresh_pct": 41.6,
        "spoiled_pct": 58.4,
        "description": "Monitors enzymatic browning, peel softening, sugar spots, and crown rot.",
    },
    "Cucumber": {
        "icon": "🥒",
        "type": "Vegetable",
        "fresh": 496,
        "spoiled": 421,
        "total": 917,
        "fresh_pct": 54.1,
        "spoiled_pct": 45.9,
        "description": "Detects water-soaking, skin pitting, shriveling, and bacterial soft rot.",
    },
    "Orange": {
        "icon": "🍊",
        "type": "Fruit",
        "fresh": 1854,
        "spoiled": 1998,
        "total": 3852,
        "fresh_pct": 48.1,
        "spoiled_pct": 51.9,
        "description": "Analyzes rind rind-breakdown, blue-green Penicillium mold, and soft decay.",
    },
    "Potato": {
        "icon": "🥔",
        "type": "Vegetable",
        "fresh": 536,
        "spoiled": 802,
        "total": 1338,
        "fresh_pct": 40.1,
        "spoiled_pct": 59.9,
        "description": "Identifies tuber greening (solanine), sprouting, dry rot, and black heart.",
    },
    "Tomato": {
        "icon": "🍅",
        "type": "Vegetable",
        "fresh": 1857,
        "spoiled": 1811,
        "total": 3668,
        "fresh_pct": 50.6,
        "spoiled_pct": 49.4,
        "description": "Evaluates pericarp turgidity, blossom-end rot, fungal hyphae, and collapse.",
    },
}

# Dataset Split Distribution
DATASET_SPLITS: Dict[str, Dict[str, int]] = {
    "Training": {"total": 13659, "fresh": 6152, "spoiled": 7507},
    "Validation": {"total": 2924, "fresh": 1317, "spoiled": 1607},
    "Testing": {"total": 2939, "fresh": 1324, "spoiled": 1615},
}

# Dataset Cleaning & Quality Verification Audit
DATASET_CLEANING_AUDIT: Dict[str, Any] = {
    "exact_duplicates_removed": 6693,
    "corrupted_images_reported": 0,
    "contradictory_duplicates_flagged": 0,
    "near_duplicate_pairs_flagged": 0,
    "data_leakage_across_splits": "Zero overlaps verified",
}


def is_supported_category(category: str) -> bool:
    """Check if a category is supported by the 6-class dataset."""
    return category in SUPPORTED_CATEGORIES


# ============================================================================
# 2. STRICT BINARY CLASSIFICATION (Fresh & Spoiled Only)
# ============================================================================
FRESHNESS_CLASSES: Tuple[str, str] = ("Fresh", "Spoiled")

CLASS_COLORS: Dict[str, str] = {
    "Fresh": "#10B981",    # Emerald Green
    "Spoiled": "#EF4444",  # Crimson Red
}

CLASS_BG_COLORS: Dict[str, str] = {
    "Fresh": "rgba(16, 185, 129, 0.12)",
    "Spoiled": "rgba(239, 68, 68, 0.12)",
}

CLASS_BORDER_COLORS: Dict[str, str] = {
    "Fresh": "#10B981",
    "Spoiled": "#EF4444",
}

CLASS_BADGE_TEXT_COLORS: Dict[str, str] = {
    "Fresh": "#10B981",
    "Spoiled": "#EF4444",
}

CLASS_ICONS: Dict[str, str] = {
    "Fresh": "🟢",
    "Spoiled": "🔴",
}

# Storage Conditions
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

# Explicit Food Safety Disclaimer
FOOD_SAFETY_DISCLAIMER = (
    "⚠️ **Important Food Safety Disclaimer**: FreshCheck AI provides optical assessments "
    "based on surface computer vision analysis. Visual inspection cannot confirm complete internal bacteriological safety "
    "or detect deep bacterial pathogens. When spoilage is suspected, avoid consumption."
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
    "TOTAL_DATASET_IMAGES",
    "TOTAL_FRESH_IMAGES",
    "TOTAL_SPOILED_IMAGES",
    "TOTAL_CATEGORIES_COUNT",
    "SUPPORTED_CATEGORIES",
    "CATEGORY_ICONS",
    "CATEGORY_METRICS",
    "DATASET_SPLITS",
    "DATASET_CLEANING_AUDIT",
    "is_supported_category",
    "FRESHNESS_CLASSES",
    "CLASS_COLORS",
    "CLASS_BG_COLORS",
    "CLASS_BORDER_COLORS",
    "CLASS_BADGE_TEXT_COLORS",
    "CLASS_ICONS",
    "STORAGE_CONDITIONS",
    "ALLOWED_IMAGE_EXTENSIONS",
    "MAX_IMAGE_SIZE_MB",
    "APP_NAME",
    "APP_SUBTITLE",
    "APP_VERSION",
    "APP_ICON",
    "FOOD_SAFETY_DISCLAIMER",
]
