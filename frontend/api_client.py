"""API Client for FreshCheck AI FastAPI Backend.

Provides production-grade HTTP communication with the backend service,
including authentication, health probing, prediction requests, and scan history.
"""

from __future__ import annotations

import io
import logging
import mimetypes
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import requests
from PIL import Image

from frontend.config import (
    API_AUTH_FORGOT_PASSWORD,
    API_AUTH_LOGIN,
    API_AUTH_LOGOUT,
    API_AUTH_ME,
    API_AUTH_SIGNUP,
    API_CLEAR_HISTORY_ENDPOINT,
    API_HEALTH_ENDPOINT,
    API_HISTORY_ENDPOINT,
    API_PREDICT_ENDPOINT,
    DEFAULT_BACKEND_URL,
    REQUEST_TIMEOUT_SECONDS,
    SUPPORTED_CATEGORIES,
)

logger = logging.getLogger("FreshCheckAI.FrontendAPI")


class BackendError(Exception):
    """Base exception for backend communication failures."""


class BackendConnectionError(BackendError):
    """Raised when the backend server is unreachable or offline."""


class BackendTimeoutError(BackendError):
    """Raised when backend fails to respond within timeout limit."""


class BackendAPIError(BackendError):
    """Raised when backend returns an HTTP 4xx or 5xx error."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"Backend API Error ({status_code}): {detail}")
        self.status_code = status_code
        self.detail = detail


class AuthenticationError(BackendError):
    """Raised when authentication credentials or token are invalid."""

    def __init__(self, detail: str, status_code: int = 401) -> None:
        super().__init__(f"Authentication Error: {detail}")
        self.detail = detail
        self.status_code = status_code


class FreshCheckAPIClient:
    """Production client for communicating with the FreshCheck AI FastAPI backend."""

    def __init__(self, base_url: Optional[str] = None) -> None:
        self.base_url = (base_url or DEFAULT_BACKEND_URL).rstrip("/")

    def set_base_url(self, new_url: str) -> None:
        """Dynamically update backend URL."""
        self.base_url = new_url.rstrip("/")

    def check_health(self) -> Dict[str, Any]:
        """Probe backend health endpoint.

        Returns:
            Dict[str, Any]: Health details, e.g. {'status': 'healthy', 'latency_ms': 12.4}

        Raises:
            BackendConnectionError: If server cannot be reached.
            BackendTimeoutError: If request times out.
        """
        start_time = time.perf_counter()
        url = f"{self.base_url}{API_HEALTH_ENDPOINT}"
        try:
            resp = requests.get(url, timeout=3.0)
            latency_ms = round((time.perf_counter() - start_time) * 1000, 1)

            if resp.status_code == 200:
                data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
                data["status"] = "healthy"
                data["latency_ms"] = latency_ms
                data["url"] = self.base_url
                return data
            else:
                return {
                    "status": "degraded",
                    "status_code": resp.status_code,
                    "latency_ms": latency_ms,
                    "url": self.base_url,
                }
        except requests.exceptions.Timeout as exc:
            raise BackendTimeoutError(
                f"Health check timed out after 3.0s connecting to {self.base_url}"
            ) from exc
        except (requests.exceptions.ConnectionError, requests.exceptions.RequestException) as exc:
            raise BackendConnectionError(
                f"Could not connect to backend server at {self.base_url}. Please ensure FastAPI is running."
            ) from exc

    # ========================================================================
    # AUTHENTICATION ENDPOINTS
    # ========================================================================
    def signup(self, full_name: str, email: str, password: str) -> Dict[str, Any]:
        """Register a new user account.

        Args:
            full_name: User's display name.
            email: Account email.
            password: User password.

        Returns:
            Dict[str, Any]: Registration result (user info and optional initial token).

        Raises:
            BackendConnectionError: If server is offline.
            BackendAPIError: If email is taken or validation fails.
        """
        url = f"{self.base_url}{API_AUTH_SIGNUP}"
        payload = {
            "full_name": full_name.strip(),
            "email": email.strip().lower(),
            "password": password,
        }
        try:
            resp = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.exceptions.Timeout as exc:
            raise BackendTimeoutError("Sign up request timed out.") from exc
        except (requests.exceptions.ConnectionError, requests.exceptions.RequestException) as exc:
            raise BackendConnectionError(f"Could not reach {url} to create account.") from exc

        if resp.status_code not in (200, 201):
            detail = self._extract_error_detail(resp)
            raise BackendAPIError(resp.status_code, detail)

        try:
            return resp.json()
        except Exception:
            return {"status": "success", "message": "Account created successfully."}

    def login(self, email: str, password: str) -> Dict[str, Any]:
        """Authenticate user credentials and receive access token.

        Args:
            email: Account email.
            password: Password.

        Returns:
            Dict[str, Any]: Auth response with access_token and user profile.

        Raises:
            AuthenticationError: On 401 or invalid credentials.
            BackendConnectionError: If server is offline.
            BackendAPIError: On unexpected server errors.
        """
        url = f"{self.base_url}{API_AUTH_LOGIN}"
        payload = {
            "email": email.strip().lower(),
            "password": password,
        }
        try:
            resp = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.exceptions.Timeout as exc:
            raise BackendTimeoutError("Sign in request timed out.") from exc
        except (requests.exceptions.ConnectionError, requests.exceptions.RequestException) as exc:
            raise BackendConnectionError(f"Could not reach {url} to authenticate.") from exc

        if resp.status_code in (401, 403):
            detail = self._extract_error_detail(resp, default="Invalid email or password.")
            raise AuthenticationError(detail, status_code=resp.status_code)
        elif resp.status_code != 200:
            detail = self._extract_error_detail(resp)
            raise BackendAPIError(resp.status_code, detail)

        try:
            return resp.json()
        except Exception as exc:
            raise BackendAPIError(200, "Backend returned invalid non-JSON auth response.") from exc

    def get_me(self, token: str) -> Dict[str, Any]:
        """Fetch current authenticated user profile using token.

        Args:
            token: Bearer JWT or session token.

        Returns:
            Dict[str, Any]: Current user profile.
        """
        url = f"{self.base_url}{API_AUTH_ME}"
        headers = {"Authorization": f"Bearer {token}"}
        try:
            resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.exceptions.Timeout as exc:
            raise BackendTimeoutError("User profile request timed out.") from exc
        except (requests.exceptions.ConnectionError, requests.exceptions.RequestException) as exc:
            raise BackendConnectionError(f"Could not connect to {url}.") from exc

        if resp.status_code in (401, 403):
            raise AuthenticationError("Session expired or invalid token.", status_code=resp.status_code)
        elif resp.status_code != 200:
            detail = self._extract_error_detail(resp)
            raise BackendAPIError(resp.status_code, detail)

        return resp.json()

    def logout(self, token: Optional[str] = None) -> Dict[str, Any]:
        """Terminate authentication session."""
        url = f"{self.base_url}{API_AUTH_LOGOUT}"
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            resp = requests.post(url, headers=headers, timeout=5.0)
            if resp.status_code == 200 and resp.text:
                return resp.json()
        except Exception:
            pass
        return {"status": "success", "message": "Logged out successfully."}

    # ========================================================================
    # PREDICTION & HISTORY ENDPOINTS
    # ========================================================================
    def predict(
        self,
        image_bytes: bytes,
        filename: str,
        category: str,
        temperature_celsius: Optional[float] = None,
        storage_condition: Optional[str] = None,
        storage_duration_days: Optional[float] = None,
        storage_duration_hours: Optional[float] = None,
        token: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Send food image and metadata to backend POST /predict endpoint.

        Args:
            image_bytes: Raw bytes of the uploaded image.
            filename: Original image filename (e.g. 'apple.jpg').
            category: Food category ('Fruits', 'Vegetables', 'Meat', 'Dairy').
            temperature_celsius: Optional temperature in Celsius.
            storage_condition: Optional condition (e.g. 'Refrigerated').
            storage_duration_days: Optional duration in days.
            storage_duration_hours: Optional duration in hours.
            token: Optional bearer auth token for user attribution.

        Returns:
            Dict[str, Any]: Parsed backend prediction response conforming to contract.
        """
        cat_check = category or "Produce"
        if cat_check not in SUPPORTED_CATEGORIES and cat_check not in ("Produce", "Food Item", "Fruits", "Vegetables"):
            raise ValueError(
                f"Unsupported food category '{category}'. FreshCheck AI currently supports only: {SUPPORTED_CATEGORIES}"
            )

        url = f"{self.base_url}{API_PREDICT_ENDPOINT}"

        mime_type, _ = mimetypes.guess_type(filename)
        mime_type = mime_type or "image/jpeg"

        files = {
            "file": (filename, image_bytes, mime_type),
        }

        data: Dict[str, Any] = {
            "category": category,
        }
        if temperature_celsius is not None:
            data["temperature_celsius"] = str(temperature_celsius)
        if storage_condition:
            data["storage_condition"] = storage_condition
        if storage_duration_days is not None:
            data["storage_duration_days"] = str(storage_duration_days)
        if storage_duration_hours is not None:
            data["storage_duration_hours"] = str(storage_duration_hours)

        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        try:
            resp = requests.post(
                url,
                files=files,
                data=data,
                headers=headers,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.exceptions.Timeout as exc:
            raise BackendTimeoutError(
                f"Prediction request timed out after {REQUEST_TIMEOUT_SECONDS}s."
            ) from exc
        except (requests.exceptions.ConnectionError, requests.exceptions.RequestException) as exc:
            raise BackendConnectionError(
                f"Failed to reach backend at {url}. Ensure server is running."
            ) from exc

        if resp.status_code != 200:
            detail = self._extract_error_detail(resp)
            raise BackendAPIError(resp.status_code, detail)

        try:
            payload = resp.json()
        except ValueError as exc:
            raise BackendAPIError(200, "Backend returned invalid non-JSON response.") from exc

        # Contract compatibility normalization
        predicted_class = payload.get("predicted_class")
        if not predicted_class and "prediction" in payload:
            prediction = payload["prediction"]
            payload["predicted_class"] = prediction.get("predicted_class")
            payload["confidence"] = prediction.get("confidence")
            payload["probabilities"] = prediction.get("probabilities")
            payload["category"] = prediction.get("category", category)

        if "category" not in payload:
            payload["category"] = category

        return payload

    def get_history(self, token: Optional[str] = None) -> List[Dict[str, Any]]:
        """Fetch historical scans from backend GET /history endpoint.

        Args:
            token: Optional bearer auth token for user-specific history.

        Returns:
            List[Dict[str, Any]]: List of scan records.
        """
        url = f"{self.base_url}{API_HISTORY_ENDPOINT}"
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        try:
            resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.exceptions.Timeout as exc:
            raise BackendTimeoutError("History request timed out.") from exc
        except (requests.exceptions.ConnectionError, requests.exceptions.RequestException) as exc:
            raise BackendConnectionError(
                f"Could not connect to {url} to retrieve scan history."
            ) from exc

        if resp.status_code != 200:
            detail = self._extract_error_detail(resp)
            raise BackendAPIError(resp.status_code, detail)

        try:
            data = resp.json()
            if isinstance(data, list):
                return data
            elif isinstance(data, dict) and "history" in data:
                return data["history"]
            return []
        except ValueError as exc:
            raise BackendAPIError(200, "Invalid JSON in history response.") from exc

    def clear_history(self, token: Optional[str] = None) -> Dict[str, Any]:
        """Request backend to clear scan history."""
        url = f"{self.base_url}{API_CLEAR_HISTORY_ENDPOINT}"
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        try:
            resp = requests.delete(url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
            if resp.status_code in (404, 405):
                fallback_url = f"{self.base_url}{API_HISTORY_ENDPOINT}/clear"
                resp = requests.post(fallback_url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.exceptions.Timeout as exc:
            raise BackendTimeoutError("Clear history request timed out.") from exc
        except (requests.exceptions.ConnectionError, requests.exceptions.RequestException) as exc:
            raise BackendConnectionError(
                f"Could not connect to {url} to clear scan history."
            ) from exc

        if resp.status_code not in (200, 204):
            detail = self._extract_error_detail(resp)
            raise BackendAPIError(resp.status_code, detail)

        try:
            return resp.json() if resp.status_code == 200 and resp.text else {"status": "success"}
        except Exception:
            return {"status": "success"}

    def _extract_error_detail(self, resp: requests.Response, default: str = "Unknown error") -> str:
        """Helper to extract clean error message from API response."""
        try:
            err_json = resp.json()
            return str(err_json.get("detail", err_json.get("message", default)))
        except Exception:
            return resp.text or f"HTTP {resp.status_code}"


# ============================================================================
# MOCK CLIENT FOR OFFLINE INTEGRATION & UNIT TESTS ONLY
# ============================================================================
class MockFreshCheckClient(FreshCheckAPIClient):
    """Mock client used strictly in unit tests when backend is not running."""

    def __init__(self) -> None:
        super().__init__(base_url="http://mock-local-ui-dev")
        self._users: Dict[str, Dict[str, Any]] = {
            "demo@freshcheck.ai": {
                "id": "usr_001",
                "name": "Alex Morgan",
                "email": "demo@freshcheck.ai",
                "password": "Password123",
            }
        }
        self._mock_history: List[Dict[str, Any]] = [
            {
                "id": "scan_001",
                "timestamp": "2026-11-25T08:30:15Z",
                "category": "Fruits",
                "predicted_class": "Fresh",
                "confidence": 0.9412,
                "probabilities": {"Fresh": 0.9412, "Moderate": 0.0450, "Spoiled": 0.0138},
                "temperature_celsius": 4.0,
                "storage_condition": "Refrigerated",
                "storage_duration_days": 2.0,
                "_is_mock": True,
            },
            {
                "id": "scan_002",
                "timestamp": "2026-11-25T09:15:42Z",
                "category": "Vegetables",
                "predicted_class": "Moderate",
                "confidence": 0.7850,
                "probabilities": {"Fresh": 0.1620, "Moderate": 0.7850, "Spoiled": 0.0530},
                "temperature_celsius": 18.0,
                "storage_condition": "Room Temperature",
                "storage_duration_days": 5.0,
                "_is_mock": True,
            },
            {
                "id": "scan_003",
                "timestamp": "2026-11-25T10:05:11Z",
                "category": "Meat",
                "predicted_class": "Spoiled",
                "confidence": 0.9630,
                "probabilities": {"Fresh": 0.0110, "Moderate": 0.0260, "Spoiled": 0.9630},
                "temperature_celsius": 12.0,
                "storage_condition": "Cool & Dry",
                "storage_duration_days": 4.0,
                "_is_mock": True,
            },
            {
                "id": "scan_004",
                "timestamp": "2026-11-25T10:45:00Z",
                "category": "Dairy",
                "predicted_class": "Fresh",
                "confidence": 0.9120,
                "probabilities": {"Fresh": 0.9120, "Moderate": 0.0710, "Spoiled": 0.0170},
                "temperature_celsius": 3.5,
                "storage_condition": "Refrigerated",
                "storage_duration_days": 1.0,
                "_is_mock": True,
            },
            {
                "id": "scan_005",
                "timestamp": "2026-11-25T11:00:00Z",
                "category": "Fruits",
                "predicted_class": "Spoiled",
                "confidence": 0.8840,
                "probabilities": {"Fresh": 0.0410, "Moderate": 0.0750, "Spoiled": 0.8840},
                "temperature_celsius": 24.0,
                "storage_condition": "Room Temperature",
                "storage_duration_days": 7.0,
                "_is_mock": True,
            },
        ]

    def check_health(self) -> Dict[str, Any]:
        return {
            "status": "mock_mode",
            "latency_ms": 1.0,
            "url": "http://mock-service",
            "_is_mock": True,
        }

    def signup(self, full_name: str, email: str, password: str) -> Dict[str, Any]:
        email_clean = email.strip().lower()
        if email_clean in self._users:
            raise BackendAPIError(400, "An account with this email address already exists.")
        user = {
            "id": f"usr_{len(self._users) + 1:03d}",
            "name": full_name.strip(),
            "email": email_clean,
            "password": password,
        }
        self._users[email_clean] = user
        return {
            "status": "success",
            "access_token": f"mock_token_{user['id']}",
            "token_type": "bearer",
            "user": {"id": user["id"], "name": user["name"], "email": user["email"]},
        }

    def login(self, email: str, password: str) -> Dict[str, Any]:
        email_clean = email.strip().lower()
        user = self._users.get(email_clean)
        if not user or user["password"] != password:
            raise AuthenticationError("Invalid email or password.", status_code=401)
        return {
            "status": "success",
            "access_token": f"mock_token_{user['id']}",
            "token_type": "bearer",
            "user": {"id": user["id"], "name": user["name"], "email": user["email"]},
        }

    def get_me(self, token: str) -> Dict[str, Any]:
        if not token or not token.startswith("mock_token_"):
            raise AuthenticationError("Invalid or expired session token.", status_code=401)
        usr_id = token.replace("mock_token_", "")
        for u in self._users.values():
            if u["id"] == usr_id:
                return {"id": u["id"], "name": u["name"], "email": u["email"]}
        return {"id": "usr_001", "name": "Alex Morgan", "email": "demo@freshcheck.ai"}

    def logout(self, token: Optional[str] = None) -> Dict[str, Any]:
        return {"status": "success", "message": "Successfully logged out."}

    def predict(
        self,
        image_bytes: bytes,
        filename: str,
        category: str,
        temperature_celsius: Optional[float] = None,
        storage_condition: Optional[str] = None,
        storage_duration_days: Optional[float] = None,
        storage_duration_hours: Optional[float] = None,
        token: Optional[str] = None,
    ) -> Dict[str, Any]:
        cat_check = category or "Produce"
        if cat_check not in SUPPORTED_CATEGORIES and cat_check not in ("Produce", "Food Item", "Fruits", "Vegetables"):
            raise ValueError(
                f"Unsupported food category '{category}'. FreshCheck AI currently supports only: {SUPPORTED_CATEGORIES}"
            )

        simulated_class = "Fresh"
        probs = {"Fresh": 0.9450, "Spoiled": 0.0550}
        record = {
            "id": f"scan_{len(self._mock_history) + 1:03d}",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "predicted_class": simulated_class,
            "confidence": 0.9250,
            "probabilities": probs,
            "category": category,
            "metadata": {
                "category": category,
                "temperature_celsius": temperature_celsius,
                "storage_condition": storage_condition,
                "storage_duration_days": storage_duration_days,
            },
            "_is_mock": True,
        }
        self._mock_history.insert(0, record)
        return record

    def get_history(self, token: Optional[str] = None) -> List[Dict[str, Any]]:
        return list(self._mock_history)

    def clear_history(self, token: Optional[str] = None) -> Dict[str, Any]:
        count = len(self._mock_history)
        self._mock_history.clear()
        return {"status": "success", "deleted_count": count}
