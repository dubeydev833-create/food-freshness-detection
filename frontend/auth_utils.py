"""Authentication utilities and validation helpers for FreshCheck AI."""

import re
from typing import Any, Dict, Optional, Tuple
import streamlit as st

EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")


def validate_email(email: str) -> Tuple[bool, str]:
    """Validate email format.

    Args:
        email: Email string to test.

    Returns:
        Tuple[bool, str]: (is_valid, error_message)
    """
    if not email or not email.strip():
        return False, "Email address is required."
    clean = email.strip()
    if not EMAIL_REGEX.match(clean):
        return False, "Please enter a valid email address (e.g., user@example.com)."
    return True, ""


def validate_password(password: str, confirm_password: Optional[str] = None) -> Tuple[bool, str]:
    """Validate password complexity and confirmation match.

    Args:
        password: Password string.
        confirm_password: Optional confirmation password to verify match.

    Returns:
        Tuple[bool, str]: (is_valid, error_message)
    """
    if not password:
        return False, "Password is required."
    if len(password) < 8:
        return False, "Password must be at least 8 characters long."
    if not any(c.isalpha() for c in password):
        return False, "Password must contain at least one letter."
    if not any(c.isdigit() for c in password):
        return False, "Password must contain at least one number."
    if confirm_password is not None and password != confirm_password:
        return False, "Passwords do not match. Please re-enter."
    return True, ""


def is_authenticated() -> bool:
    """Check if current session has an active, authenticated user."""
    return bool(st.session_state.get("auth_token") and st.session_state.get("user_profile"))


def get_current_user() -> Optional[Dict[str, Any]]:
    """Retrieve current authenticated user profile."""
    return st.session_state.get("user_profile")


def get_auth_token() -> Optional[str]:
    """Retrieve current session authentication token."""
    return st.session_state.get("auth_token")


def set_auth_session(token: str, user: Dict[str, Any]) -> None:
    """Store token and user details in Streamlit session state."""
    st.session_state["auth_token"] = token
    st.session_state["user_profile"] = user


def clear_auth_session() -> None:
    """Clear authentication session state on logout."""
    st.session_state.pop("auth_token", None)
    st.session_state.pop("user_profile", None)
