"""Unit tests for FreshCheck AI binary inference engine and pipeline.

Uses isolated mock/fake model doubles because the real trained .keras binary
and TensorFlow runtime are not bundled in the repository.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from image_processing.exceptions import (
    ImageValidationError,
    MetadataValidationError,
    ModelInferenceError,
    ModelNotFoundError,
)
from image_processing.inference import (
    CLASS_NAMES,
    FoodFreshnessInferenceEngine,
    MockInferenceEngine,
    format_freshness_output,
)
from image_processing.pipeline import run_freshness_analysis


class FakeKerasModel:
    """Isolated test double simulating a loaded Keras binary classifier."""

    def __init__(
        self,
        output: np.ndarray,
        input_shape=(None, 224, 224, 3),
        output_shape=(None, 2),
    ) -> None:
        self._output = output
        self.input_shape = input_shape
        self.output_shape = output_shape
        self.last_input: np.ndarray | None = None

    def __call__(self, tensor: np.ndarray, training: bool = False) -> np.ndarray:
        self.last_input = tensor
        return self._output


def _load_engine_with_fake_model(
    model_path: Path,
    fake_model: FakeKerasModel,
) -> FoodFreshnessInferenceEngine:
    """Instantiate FoodFreshnessInferenceEngine using a mocked Keras loader."""
    FoodFreshnessInferenceEngine._cached_instance = None
    FoodFreshnessInferenceEngine._cached_model_path = None
    fake_keras = SimpleNamespace(
        models=SimpleNamespace(load_model=MagicMock(return_value=fake_model))
    )
    with patch.dict(sys.modules, {"keras": fake_keras}):
        return FoodFreshnessInferenceEngine(model_path=model_path)


class TestStandardOutputContract:
    """Tests for binary output dictionary contract."""

    def test_format_freshness_output_exact_structure(self):
        probs = {"Fresh": 0.98, "Spoiled": 0.02}
        result = format_freshness_output(
            predicted_class="Fresh",
            confidence=0.98,
            probabilities=probs,
            category="Fruits",
        )

        assert set(result.keys()) == {
            "predicted_class",
            "confidence",
            "probabilities",
            "category",
        }
        assert result["predicted_class"] == "Fresh"
        assert result["confidence"] == 0.98
        assert result["category"] == "Fruits"
        assert set(result["probabilities"].keys()) == {"Fresh", "Spoiled"}
        assert "Moderate" not in result["probabilities"]
        assert result["probabilities"]["Fresh"] == 0.98
        assert result["probabilities"]["Spoiled"] == 0.02

    def test_class_names_exact_binary_order(self):
        assert CLASS_NAMES == ("Fresh", "Spoiled")
        assert CLASS_NAMES[0] == "Fresh"
        assert CLASS_NAMES[1] == "Spoiled"
        assert "Moderate" not in CLASS_NAMES

    def test_format_rejects_moderate_class(self):
        with pytest.raises(ModelInferenceError, match="Unsupported predicted class"):
            format_freshness_output(
                predicted_class="Moderate",
                confidence=0.80,
                probabilities={"Fresh": 0.1, "Spoiled": 0.1},
                category="Fruits",
            )


class TestInferenceEngineModelHandling:
    """Tests for model loading, shape validation, class mapping, and caching."""

    def test_missing_model_file_raises_sanitized_error(self, tmp_path: Path):
        missing_path = tmp_path / "nonexistent_model.keras"
        with pytest.raises(ModelNotFoundError) as exc_info:
            FoodFreshnessInferenceEngine(model_path=missing_path)
        assert str(tmp_path) not in str(exc_info.value)

    def test_model_singleton_caching(self, dummy_keras_model_path: Path):
        FoodFreshnessInferenceEngine._cached_instance = None
        FoodFreshnessInferenceEngine._cached_model_path = None
        fake_model = FakeKerasModel(np.array([[0.9, 0.1]], dtype=np.float32))
        fake_keras = SimpleNamespace(
            models=SimpleNamespace(load_model=MagicMock(return_value=fake_model))
        )
        with patch.dict(sys.modules, {"keras": fake_keras}):
            engine1 = FoodFreshnessInferenceEngine.get_instance(dummy_keras_model_path)
            engine2 = FoodFreshnessInferenceEngine.get_instance(dummy_keras_model_path)
            assert engine1 is engine2
            assert engine1.normalization_mode == "centered"
            assert fake_keras.models.load_model.call_count == 1

    def test_rejects_incompatible_model_input_shape(self, dummy_keras_model_path: Path):
        bad_model = FakeKerasModel(
            np.array([[0.9, 0.1]], dtype=np.float32),
            input_shape=(None, 128, 128, 3),
            output_shape=(None, 2),
        )
        with pytest.raises(ModelInferenceError, match="input shape"):
            _load_engine_with_fake_model(dummy_keras_model_path, bad_model)

    def test_rejects_three_class_model_output_shape(self, dummy_keras_model_path: Path):
        bad_model = FakeKerasModel(
            np.array([[0.8, 0.1, 0.1]], dtype=np.float32),
            input_shape=(None, 224, 224, 3),
            output_shape=(None, 3),
        )
        with pytest.raises(ModelInferenceError, match="output shape"):
            _load_engine_with_fake_model(dummy_keras_model_path, bad_model)

    def test_index_0_maps_to_fresh_and_index_1_maps_to_spoiled(
        self,
        dummy_keras_model_path: Path,
        sample_jpeg_file: Path,
    ):
        fresh_model = FakeKerasModel(np.array([[0.87, 0.13]], dtype=np.float32))
        engine_fresh = _load_engine_with_fake_model(dummy_keras_model_path, fresh_model)
        res_fresh = engine_fresh.predict(sample_jpeg_file, category="Fruits")
        assert res_fresh["predicted_class"] == "Fresh"
        assert res_fresh["confidence"] == 0.87
        assert res_fresh["probabilities"] == {"Fresh": 0.87, "Spoiled": 0.13}
        assert fresh_model.last_input is not None
        assert fresh_model.last_input.shape == (1, 224, 224, 3)
        assert fresh_model.last_input.dtype == np.float32
        assert fresh_model.last_input.min() >= -1.0
        assert fresh_model.last_input.max() <= 1.0

        spoiled_model = FakeKerasModel(np.array([[0.12, 0.88]], dtype=np.float32))
        engine_spoiled = _load_engine_with_fake_model(dummy_keras_model_path, spoiled_model)
        res_spoiled = engine_spoiled.predict(sample_jpeg_file, category="Vegetables")
        assert res_spoiled["predicted_class"] == "Spoiled"
        assert res_spoiled["confidence"] == 0.88
        assert res_spoiled["probabilities"] == {"Fresh": 0.12, "Spoiled": 0.88}
        assert pytest.approx(sum(res_spoiled["probabilities"].values()), abs=1e-2) == 1.0

    @pytest.mark.parametrize(
        "bad_output",
        [
            np.array([[0.7, 0.2, 0.1]], dtype=np.float32),  # 3 classes
            np.array([0.8, 0.2], dtype=np.float32),  # missing batch dim
            np.array([[0.8, 0.2], [0.5, 0.5]], dtype=np.float32),  # wrong batch size
        ],
    )
    def test_rejects_invalid_prediction_output_shape(
        self,
        dummy_keras_model_path: Path,
        bad_output: np.ndarray,
    ):
        model = FakeKerasModel(bad_output)
        engine = _load_engine_with_fake_model(dummy_keras_model_path, model)
        tensor = np.zeros((1, 224, 224, 3), dtype=np.float32)
        with pytest.raises(ModelInferenceError, match="Invalid model output shape"):
            engine.predict_tensor(tensor, category="Fruits")

    @pytest.mark.parametrize(
        "bad_probs",
        [
            np.array([[float("nan"), 0.5]], dtype=np.float32),
            np.array([[float("inf"), 0.0]], dtype=np.float32),
            np.array([[-0.1, 1.1]], dtype=np.float32),  # out of [0, 1]
            np.array([[2.5, -1.2]], dtype=np.float32),  # raw logits must NOT be softmaxed
            np.array([[0.4, 0.4]], dtype=np.float32),  # does not sum to ~1.0
        ],
    )
    def test_rejects_invalid_probabilities_without_silent_softmax(
        self,
        dummy_keras_model_path: Path,
        bad_probs: np.ndarray,
    ):
        model = FakeKerasModel(bad_probs)
        engine = _load_engine_with_fake_model(dummy_keras_model_path, model)
        tensor = np.zeros((1, 224, 224, 3), dtype=np.float32)
        with pytest.raises(ModelInferenceError):
            engine.predict_tensor(tensor, category="Fruits")

    def test_predict_tensor_invalid_input_shape_raises(self, dummy_keras_model_path: Path):
        model = FakeKerasModel(np.array([[0.9, 0.1]], dtype=np.float32))
        engine = _load_engine_with_fake_model(dummy_keras_model_path, model)
        invalid_tensor = np.zeros((224, 224, 3), dtype=np.float32)
        with pytest.raises(ImageValidationError, match="Expected tensor of shape"):
            engine.predict_tensor(invalid_tensor, category="Fruits")

    def test_predict_tensor_rejects_non_float32(self, dummy_keras_model_path: Path):
        model = FakeKerasModel(np.array([[0.9, 0.1]], dtype=np.float32))
        engine = _load_engine_with_fake_model(dummy_keras_model_path, model)
        uint8_tensor = np.zeros((1, 224, 224, 3), dtype=np.uint8)
        with pytest.raises(ImageValidationError, match="float32"):
            engine.predict_tensor(uint8_tensor, category="Fruits")

    @pytest.mark.parametrize("bad_cat", ["Meat", "Dairy"])
    def test_predict_tensor_rejects_meat_and_dairy(
        self,
        dummy_keras_model_path: Path,
        bad_cat: str,
    ):
        model = FakeKerasModel(np.array([[0.9, 0.1]], dtype=np.float32))
        engine = _load_engine_with_fake_model(dummy_keras_model_path, model)
        tensor = np.zeros((1, 224, 224, 3), dtype=np.float32)
        with pytest.raises(MetadataValidationError, match="Unsupported food category"):
            engine.predict_tensor(tensor, category=bad_cat)


class TestMockInferenceEngine:
    """Tests for isolated binary mock engine (unit testing only)."""

    def test_mock_engine_returns_binary_contract(self):
        mock_engine = MockInferenceEngine(simulated_class="Fresh")
        tensor = np.zeros((1, 224, 224, 3), dtype=np.float32)
        result = mock_engine.predict_tensor(tensor, category="Vegetables")

        assert result["predicted_class"] == "Fresh"
        assert set(result["probabilities"].keys()) == {"Fresh", "Spoiled"}
        assert "Moderate" not in result["probabilities"]
        assert result["category"] == "Vegetables"
        assert result.get("_is_mock_test") is True

    def test_mock_engine_rejects_moderate(self):
        with pytest.raises(ValueError, match="simulated_class"):
            MockInferenceEngine(simulated_class="Moderate")


class TestEndToEndPipeline:
    """Tests for integrated analysis pipeline."""

    def test_run_freshness_analysis_full(
        self,
        dummy_keras_model_path: Path,
        sample_jpeg_file: Path,
    ):
        model = FakeKerasModel(np.array([[0.95, 0.05]], dtype=np.float32))
        engine = _load_engine_with_fake_model(dummy_keras_model_path, model)
        response = run_freshness_analysis(
            image_input=sample_jpeg_file,
            category="Vegetables",
            engine=engine,
            temperature_celsius=2.5,
            storage_condition="Refrigerated",
            storage_duration_days=2.0,
            include_visual_features=True,
        )

        assert "prediction" in response
        assert "metadata" in response
        assert "visual_features" in response

        pred = response["prediction"]
        assert pred["predicted_class"] == "Fresh"
        assert pred["category"] == "Vegetables"
        assert set(pred["probabilities"].keys()) == {"Fresh", "Spoiled"}

        meta = response["metadata"]
        assert meta["category"] == "Vegetables"
        assert meta["temperature_celsius"] == 2.5
        assert meta["storage_condition"] == "Refrigerated"
        assert meta["storage_duration_days"] == 2.0
        assert meta["storage_duration_hours"] is None

        vf = response["visual_features"]
        assert "color_distribution" in vf
        assert "brightness" in vf
        assert "contrast" in vf
        assert "texture" in vf

    def test_pipeline_root_and_nested_equivalence(
        self,
        dummy_keras_model_path: Path,
        sample_jpeg_file: Path,
    ):
        model = FakeKerasModel(np.array([[0.91, 0.09]], dtype=np.float32))
        engine = _load_engine_with_fake_model(dummy_keras_model_path, model)

        response = run_freshness_analysis(
            image_input=sample_jpeg_file,
            category="Fruits",
            engine=engine,
            temperature_celsius=5.0,
            storage_condition="Refrigerated",
            storage_duration_days=3.5,
            include_visual_features=False,
        )

        nested_pred = response["prediction"]
        assert response["predicted_class"] == nested_pred["predicted_class"]
        assert response["confidence"] == nested_pred["confidence"]
        assert response["probabilities"] == nested_pred["probabilities"]
        assert response["category"] == nested_pred["category"]

        # Metadata remains strictly decoupled from model prediction
        response_different_temp = run_freshness_analysis(
            image_input=sample_jpeg_file,
            category="Fruits",
            engine=engine,
            temperature_celsius=25.0,
            storage_condition="Room Temperature",
        )
        assert response["probabilities"] == response_different_temp["probabilities"]
        assert response["confidence"] == response_different_temp["confidence"]
        assert response["predicted_class"] == response_different_temp["predicted_class"]
        assert response["metadata"]["temperature_celsius"] == 5.0
        assert response_different_temp["metadata"]["temperature_celsius"] == 25.0
