"""Comprehensive API integration test suite for FreshCheck AI Backend.

Uses pytest and FastAPI TestClient with isolated test doubles to validate:
- GET / (Application status)
- GET /health (Operational health & sanitized model status)
- POST /predict (Binary MobileNetV2 contract, frontend metadata compatibility, validation, security)
- GET /history & DELETE /history (SQLite persistence & privacy compliance)
- Configuration & CORS security
"""

from __future__ import annotations

import io
from pathlib import Path
import sqlite3
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.config import resolve_model_path, settings
from backend.database import get_db, init_db
from backend.main import app
from backend.schemas.prediction import PredictionResponse
from backend.services.inference_service import InferenceService, get_inference_service
from image_processing.inference import MockInferenceEngine


@pytest.fixture
def test_db_path(tmp_path: Path) -> Path:
    """Create a temporary SQLite database path for isolated testing."""
    db_file = tmp_path / "test_freshcheck.db"
    init_db(db_file)
    return db_file


@pytest.fixture
def mock_inference_service() -> InferenceService:
    """Return an InferenceService configured with an isolated binary MockInferenceEngine."""
    mock_engine = MockInferenceEngine(simulated_class="Fresh")
    return InferenceService(engine=mock_engine)


@pytest.fixture
def client(test_db_path: Path, mock_inference_service: InferenceService):
    """FastAPI TestClient with isolated test database and mock inference engine."""

    def override_get_db():
        conn = sqlite3.connect(str(test_db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_inference_service] = lambda: mock_inference_service

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


@pytest.fixture
def valid_jpeg_bytes() -> bytes:
    """Generate valid in-memory JPEG image bytes."""
    img = Image.new("RGB", (120, 120), color=(220, 40, 40))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def valid_png_bytes() -> bytes:
    """Generate valid in-memory PNG image bytes."""
    img = Image.new("RGB", (120, 120), color=(40, 200, 40))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestConfigurationAndSecurity:
    """Tests for MODEL_PATH resolution and CORS configuration."""

    def test_cors_has_no_wildcard_with_credentials(self):
        assert "*" not in settings.CORS_ORIGINS
        assert "http://localhost:8501" in settings.CORS_ORIGINS

    def test_binary_classes_and_categories_in_settings(self):
        assert settings.FRESHNESS_CLASSES == ["Fresh", "Spoiled"]
        assert settings.VALID_CATEGORIES == frozenset({"Fruits", "Vegetables"})

    def test_resolve_relative_model_path_against_project_root(self):
        resolved = resolve_model_path("models/custom_binary.keras")
        assert resolved == (settings.BASE_DIR / "models" / "custom_binary.keras").resolve()

    def test_resolve_absolute_model_path(self, tmp_path: Path):
        abs_path = tmp_path / "trained.keras"
        resolved = resolve_model_path(str(abs_path))
        assert resolved == abs_path


class TestSystemEndpoints:
    """Tests for GET / and GET /health endpoints."""

    def test_root_status(self, client: TestClient):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["app"] == settings.PROJECT_NAME
        assert data["version"] == settings.VERSION
        assert data["status"] == "online"
        assert data["docs_url"] == "/docs"
        assert data["health_url"] == "/health"

    def test_health_check_sanitizes_internal_paths(self, client: TestClient):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["backend_running"] is True
        assert data["database_connected"] is True
        assert "model_available" in data
        assert "model_path" in data
        # Must never expose full internal directory paths
        assert str(settings.BASE_DIR) not in data["model_path"]
        assert str(settings.BASE_DIR) not in (data.get("message") or "")

    def test_cors_allows_configured_origin_and_blocks_unknown_origin(self, client: TestClient):
        ok_resp = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:8501",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert ok_resp.headers.get("access-control-allow-origin") == "http://localhost:8501"

        blocked_resp = client.options(
            "/health",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert blocked_resp.headers.get("access-control-allow-origin") is None


class TestPredictionEndpoint:
    """Tests for POST /predict binary contract and frontend compatibility."""

    def test_predict_success_frontend_compatible_contract(
        self, client: TestClient, valid_jpeg_bytes: bytes
    ):
        """Verify successful prediction matches binary contract and frontend metadata fields."""
        response = client.post(
            "/predict",
            files={"file": ("apple.jpg", valid_jpeg_bytes, "image/jpeg")},
            data={
                "category": "Fruits",
                "temperature_celsius": "22",
                "storage_condition": "Room Temperature",
                "storage_duration_days": "2",
            },
        )
        assert response.status_code == 200
        data = response.json()

        validated = PredictionResponse(**data)
        assert validated.success is True
        assert validated.category == "Fruits"
        assert validated.predicted_class == "Fresh"
        assert validated.confidence == 0.96
        assert set(data["probabilities"].keys()) == {"Fresh", "Spoiled"}
        assert "Moderate" not in data["probabilities"]
        assert validated.probabilities.Fresh == 0.96
        assert validated.probabilities.Spoiled == 0.04
        assert validated.metadata.temperature_celsius == 22.0
        assert validated.metadata.storage_condition == "Room Temperature"
        assert validated.metadata.storage_duration_days == 2.0
        assert validated.metadata.storage_duration_hours is None
        assert validated.message == "Image-based freshness prediction completed."

    def test_predict_with_duration_hours(self, client: TestClient, valid_png_bytes: bytes):
        response = client.post(
            "/predict",
            files={"file": ("spinach.png", valid_png_bytes, "image/png")},
            data={
                "category": "Vegetables",
                "storage_duration_hours": "12",
            },
        )
        assert response.status_code == 200
        meta = response.json()["metadata"]
        assert meta["storage_duration_days"] is None
        assert meta["storage_duration_hours"] == 12.0

    def test_predict_metadata_null_when_omitted(
        self, client: TestClient, valid_png_bytes: bytes
    ):
        """All four metadata fields must be null when omitted."""
        response = client.post(
            "/predict",
            files={"file": ("spinach.png", valid_png_bytes, "image/png")},
            data={"category": "Vegetables"},
        )
        assert response.status_code == 200
        meta = response.json()["metadata"]
        assert meta["temperature_celsius"] is None
        assert meta["storage_condition"] is None
        assert meta["storage_duration_days"] is None
        assert meta["storage_duration_hours"] is None

    @pytest.mark.parametrize(
        "category,expected",
        [
            ("fruits", "Fruits"),
            ("FRUITS", "Fruits"),
            ("VEGETABLES", "Vegetables"),
            (" vegetables ", "Vegetables"),
        ],
    )
    def test_predict_accepts_fruits_and_vegetables_case_insensitive(
        self, client: TestClient, valid_jpeg_bytes: bytes, category: str, expected: str
    ):
        response = client.post(
            "/predict",
            files={"file": ("food.jpg", valid_jpeg_bytes, "image/jpeg")},
            data={"category": category},
        )
        assert response.status_code == 200
        assert response.json()["category"] == expected

    @pytest.mark.parametrize("unsupported", ["Meat", "Dairy", "meat", "dairy", "Beverages"])
    def test_predict_rejects_meat_dairy_and_unsupported_categories(
        self, client: TestClient, valid_jpeg_bytes: bytes, unsupported: str
    ):
        response = client.post(
            "/predict",
            files={"file": ("food.jpg", valid_jpeg_bytes, "image/jpeg")},
            data={"category": unsupported},
        )
        assert response.status_code == 400
        assert "invalid category" in response.json()["detail"].lower()

    def test_missing_model_error_is_sanitized(
        self, test_db_path: Path, valid_jpeg_bytes: bytes
    ):
        """When real model is missing, endpoint must return HTTP 503 without filesystem paths."""
        missing_path = test_db_path.parent / "secret_dir" / "missing.keras"

        def override_get_db():
            conn = sqlite3.connect(str(test_db_path), timeout=10.0, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
            finally:
                conn.close()

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_inference_service] = lambda: InferenceService(
            model_path=missing_path
        )

        try:
            with TestClient(app) as unmocked_client:
                response = unmocked_client.post(
                    "/predict",
                    files={"file": ("food.jpg", valid_jpeg_bytes, "image/jpeg")},
                    data={"category": "Fruits"},
                )
                assert response.status_code == 503
                detail = response.json()["detail"]
                assert "unavailable" in detail.lower()
                assert "secret_dir" not in detail
                assert str(missing_path) not in detail
        finally:
            app.dependency_overrides.clear()


class TestValidationAndSecurity:
    """Tests for input validation, duration rules, and security requirements."""

    def test_reject_empty_file(self, client: TestClient):
        response = client.post(
            "/predict",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
            data={"category": "Fruits"},
        )
        assert response.status_code == 400
        assert "empty" in response.json()["detail"].lower()

    def test_reject_corrupted_image(self, client: TestClient):
        corrupt_bytes = b"\xFF\xD8\xFF\xE0\x00\x10JFIF\x00junk-payload-not-an-image"
        response = client.post(
            "/predict",
            files={"file": ("corrupt.jpg", corrupt_bytes, "image/jpeg")},
            data={"category": "Fruits"},
        )
        assert response.status_code == 400
        assert "corrupt" in response.json()["detail"].lower() or "failed" in response.json()["detail"].lower()

    def test_reject_executable_upload(self, client: TestClient):
        exe_bytes = b"MZ\x90\x00\x03\x00\x00\x00fake_windows_pe_header"
        response = client.post(
            "/predict",
            files={"file": ("malware.exe", exe_bytes, "application/x-msdownload")},
            data={"category": "Fruits"},
        )
        assert response.status_code == 415
        assert "executable" in response.json()["detail"].lower() or "prohibited" in response.json()["detail"].lower()

    def test_reject_pdf_upload(self, client: TestClient):
        pdf_bytes = b"%PDF-1.4\n1 0 obj<</Type/Catalog>>endobj\n"
        response = client.post(
            "/predict",
            files={"file": ("report.pdf", pdf_bytes, "application/pdf")},
            data={"category": "Vegetables"},
        )
        assert response.status_code == 415

    def test_reject_oversized_image(self, client: TestClient):
        oversized = b"\xFF\xD8\xFF" + b"\x00" * (11 * 1024 * 1024)
        response = client.post(
            "/predict",
            files={"file": ("huge.jpg", oversized, "image/jpeg")},
            data={"category": "Fruits"},
        )
        assert response.status_code == 413
        assert "exceeds" in response.json()["detail"].lower()

    def test_reject_out_of_bounds_temperature(
        self, client: TestClient, valid_jpeg_bytes: bytes
    ):
        response = client.post(
            "/predict",
            files={"file": ("food.jpg", valid_jpeg_bytes, "image/jpeg")},
            data={"category": "Vegetables", "temperature_celsius": "120.0"},
        )
        assert response.status_code == 400
        assert "outside realistic" in response.json()["detail"].lower()

    def test_reject_unparseable_temperature(
        self, client: TestClient, valid_jpeg_bytes: bytes
    ):
        response = client.post(
            "/predict",
            files={"file": ("food.jpg", valid_jpeg_bytes, "image/jpeg")},
            data={"category": "Fruits", "temperature_celsius": "warm"},
        )
        assert response.status_code == 400

    @pytest.mark.parametrize(
        "field,bad_value",
        [
            ("storage_duration_days", "-3"),
            ("storage_duration_hours", "-5"),
            ("storage_duration_days", "two days"),
            ("storage_duration_hours", "abc"),
            ("storage_duration_days", "nan"),
            ("storage_duration_hours", "inf"),
        ],
    )
    def test_reject_invalid_duration_values_http_400(
        self,
        client: TestClient,
        valid_jpeg_bytes: bytes,
        field: str,
        bad_value: str,
    ):
        response = client.post(
            "/predict",
            files={"file": ("food.jpg", valid_jpeg_bytes, "image/jpeg")},
            data={"category": "Vegetables", field: bad_value},
        )
        assert response.status_code == 400

    def test_reject_both_duration_fields_simultaneously_http_400(
        self, client: TestClient, valid_jpeg_bytes: bytes
    ):
        response = client.post(
            "/predict",
            files={"file": ("food.jpg", valid_jpeg_bytes, "image/jpeg")},
            data={
                "category": "Fruits",
                "storage_duration_days": "2",
                "storage_duration_hours": "48",
            },
        )
        assert response.status_code == 400
        assert "both" in response.json()["detail"].lower()


class TestHistoryEndpoints:
    """Tests for GET /history and DELETE /history endpoints."""

    def test_history_flow_and_privacy(self, client: TestClient, valid_jpeg_bytes: bytes):
        # 1. Clear initial history
        del_res = client.delete("/history")
        assert del_res.status_code == 200

        # 2. History is empty
        empty_res = client.get("/history")
        assert empty_res.status_code == 200
        assert empty_res.json()["total_count"] == 0

        # 3. Create prediction
        pred_res = client.post(
            "/predict",
            files={"file": ("broccoli.jpg", valid_jpeg_bytes, "image/jpeg")},
            data={
                "category": "Vegetables",
                "temperature_celsius": "-2.0",
                "storage_condition": "Frozen",
                "storage_duration_days": "4",
            },
        )
        assert pred_res.status_code == 200

        # 4. Verify history persisted correctly
        hist_res = client.get("/history")
        assert hist_res.status_code == 200
        data = hist_res.json()
        assert data["total_count"] == 1
        item = data["items"][0]
        assert item["category"] == "Vegetables"
        assert item["predicted_class"] == "Fresh"
        assert item["confidence"] == 0.96
        assert item["temperature_celsius"] == -2.0
        assert item["storage_condition"] == "Frozen"
        assert item["storage_duration_days"] == 4.0
        assert item["storage_duration_hours"] is None

        # PRIVACY VERIFICATION: Confirm database does not store image bytes
        assert "image" not in item
        assert "image_bytes" not in item
        assert "file_path" not in item

        # 5. Category filter
        fruit_res = client.get("/history?category=Fruits")
        assert fruit_res.json()["total_count"] == 0

        veg_res = client.get("/history?category=Vegetables")
        assert veg_res.json()["total_count"] == 1

        # 6. Clear history
        clear_res = client.delete("/history")
        assert clear_res.status_code == 200
        assert clear_res.json()["deleted_count"] == 1

        # 7. Confirm cleared
        final_res = client.get("/history")
        assert final_res.json()["total_count"] == 0
