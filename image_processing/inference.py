"""Food Freshness Inference Engine for FreshCheck AI.

Loads Member 1's trained .keras deep-learning model, runs inference on
preprocessed images, and formats predictions according to the project's
standard output contract.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# Configure logger
logger = logging.getLogger("FreshCheckAI.Inference")

from image_processing.exceptions import (
    ImageValidationError,
    ModelInferenceError,
    ModelNotFoundError,
)
from image_processing.metadata import process_food_metadata, validate_category
from image_processing.preprocessing import (
    DEFAULT_NORMALIZATION_MODE,
    DEFAULT_TARGET_SIZE,
    NormalizationMode,
    preprocess_image,
)

# Fixed binary class order required by trained MobileNetV2 model:
# Index 0 = Fresh, Index 1 = Spoiled
CLASS_NAMES: Tuple[str, str] = ("Fresh", "Spoiled")
NUM_CLASSES: int = len(CLASS_NAMES)

# Supported model formats
SUPPORTED_MODEL_EXTENSIONS = frozenset({".keras", ".h5"})


def format_freshness_output(
    predicted_class: str,
    confidence: float,
    probabilities: Dict[str, float],
    category: str,
) -> Dict[str, Any]:
    """Build the standard contract output dictionary for FreshCheck AI.

    Output Contract Structure:
        {
            "predicted_class": "Fresh",
            "confidence": 0.98,
            "probabilities": {
                "Fresh": 0.98,
                "Spoiled": 0.02
            },
            "category": "Fruits"
        }

    Args:
        predicted_class: One of 'Fresh', 'Spoiled'.
        confidence: Prediction confidence score between 0.0 and 1.0.
        probabilities: Dictionary mapping each binary class name to its probability.
        category: Food category ('Fruits', 'Vegetables').

    Returns:
        Dict[str, Any]: Exact standard contract dictionary.
    """
    canonical_cat = validate_category(category)
    if predicted_class not in CLASS_NAMES:
        raise ModelInferenceError(
            f"Unsupported predicted class '{predicted_class}'. Must be one of {CLASS_NAMES}."
        )
    return {
        "predicted_class": str(predicted_class),
        "confidence": round(float(confidence), 4),
        "probabilities": {
            cls: round(float(probabilities[cls]), 4) for cls in CLASS_NAMES
        },
        "category": canonical_cat,
    }


class FoodFreshnessInferenceEngine:
    """Production inference engine for food freshness classification.

    Loads and caches Member 1's trained Keras model, avoiding repetitive
    disk reads and model instantiation overhead across requests.
    """

    _cached_instance: Optional["FoodFreshnessInferenceEngine"] = None
    _cached_model_path: Optional[str] = None

    def __init__(
        self,
        model_path: Union[str, Path],
        target_size: Tuple[int, int] = DEFAULT_TARGET_SIZE,
        normalization_mode: NormalizationMode = DEFAULT_NORMALIZATION_MODE,
        compile_model: bool = False,
    ) -> None:
        """Initialize the inference engine by loading the trained model.

        Args:
            model_path: File path to Member 1's trained .keras or .h5 model.
            target_size: Expected input image dimensions (height, width).
            normalization_mode: Pixel normalization mode:
                - 'centered' (default): Scales [0, 255] -> [-1.0, 1.0] ((x / 127.5) - 1.0).
                  REQUIRED for the trained MobileNetV2 binary model.
                - 'rescale': Scales [0, 255] -> [0.0, 1.0] (x / 255.0).
                - 'raw': Leaves pixel values as float32 in [0.0, 255.0].
                - 'standardize': Applies ImageNet RGB channel mean and standard deviation.
            compile_model: Whether to compile the model on load (False for pure inference).

        Raises:
            ModelNotFoundError: If the model file is missing or invalid.
            ModelInferenceError: If the model fails to load or violates the binary contract.
        """
        self.model_path = Path(model_path)
        self.target_size = target_size
        self.normalization_mode = normalization_mode
        self.model = None

        self._load_model(compile_model=compile_model)

    def _validate_loaded_model_contract(self, model: Any) -> None:
        """Validate that the loaded Keras model matches the binary (224, 224, 3) -> (None, 2) contract."""
        input_shape = getattr(model, "input_shape", None)
        if input_shape is not None:
            expected_spatial = (self.target_size[0], self.target_size[1], 3)
            if (
                not isinstance(input_shape, (tuple, list))
                or len(input_shape) != 4
                or tuple(input_shape[1:]) != expected_spatial
            ):
                raise ModelInferenceError(
                    f"Loaded model input shape {input_shape} is incompatible with "
                    f"expected (None, {expected_spatial[0]}, {expected_spatial[1]}, 3)."
                )

        output_shape = getattr(model, "output_shape", None)
        if output_shape is not None:
            if (
                not isinstance(output_shape, (tuple, list))
                or len(output_shape) != 2
                or output_shape[1] != NUM_CLASSES
            ):
                raise ModelInferenceError(
                    f"Loaded model output shape {output_shape} is incompatible with "
                    f"expected binary classifier output shape (None, {NUM_CLASSES})."
                )

    def _load_model(self, compile_model: bool = False) -> None:
        """Load the Keras model weights and architecture from disk."""
        if not self.model_path.exists():
            raise ModelNotFoundError("Trained model file is missing.")

        if not self.model_path.is_file():
            raise ModelNotFoundError("Configured model path is not a valid file.")

        if self.model_path.suffix.lower() not in SUPPORTED_MODEL_EXTENSIONS:
            logger.warning(
                f"Model file extension '{self.model_path.suffix}' is non-standard. "
                f"Expected .keras or .h5."
            )

        logger.info(f"Loading trained Keras model from: {self.model_path}")
        loaded_model = None
        try:
            # Modern Keras 3 / TensorFlow Keras loader
            import keras
            loaded_model = keras.models.load_model(
                str(self.model_path), compile=compile_model
            )
            logger.info("Trained model successfully loaded into memory.")
        except Exception as exc:
            # Fallback to tf.keras if top-level keras throws
            try:
                import tensorflow as tf
                loaded_model = tf.keras.models.load_model(
                    str(self.model_path), compile=compile_model
                )
                logger.info("Trained model loaded via tf.keras fallback.")
            except Exception as inner_exc:
                logger.error(f"Failed to load model '{self.model_path}': {inner_exc}")
                raise ModelInferenceError(
                    "Failed to load trained Keras model or required ML runtime dependency."
                ) from exc

        self._validate_loaded_model_contract(loaded_model)
        self.model = loaded_model

    @classmethod
    def get_instance(
        cls,
        model_path: Union[str, Path],
        target_size: Tuple[int, int] = DEFAULT_TARGET_SIZE,
        normalization_mode: NormalizationMode = DEFAULT_NORMALIZATION_MODE,
    ) -> "FoodFreshnessInferenceEngine":
        """Get or initialize singleton instance of the inference engine.

        Ensures the model is loaded only once across the application lifecycle.

        Args:
            model_path: Path to the trained model file.
            target_size: Model input dimensions.
            normalization_mode: Normalization mode.

        Returns:
            FoodFreshnessInferenceEngine: Reusable engine instance.
        """
        path_str = str(Path(model_path).resolve())
        if cls._cached_instance is None or cls._cached_model_path != path_str:
            cls._cached_instance = cls(
                model_path=model_path,
                target_size=target_size,
                normalization_mode=normalization_mode,
            )
            cls._cached_model_path = path_str
        return cls._cached_instance

    def predict_tensor(
        self,
        input_tensor: np.ndarray,
        category: str = "Fruits",
    ) -> Dict[str, Any]:
        """Run inference on an already preprocessed batch tensor.

        Args:
            input_tensor: Preprocessed NumPy array with shape (1, 224, 224, 3) and dtype float32.
            category: Food category string ('Fruits', 'Vegetables').

        Returns:
            Dict[str, Any]: Formatted result dictionary conforming to standard output contract.

        Raises:
            ModelInferenceError: If inference execution or output validation fails.
            ImageValidationError: If tensor shape or dtype is invalid.
            MetadataValidationError: If food category is unsupported.
        """
        canonical_category = validate_category(category)

        if self.model is None:
            raise ModelInferenceError("Model is not loaded.")

        if not isinstance(input_tensor, np.ndarray):
            raise ImageValidationError(f"Expected numpy ndarray, got {type(input_tensor)}")

        expected_shape = (1, self.target_size[0], self.target_size[1], 3)
        if input_tensor.shape != expected_shape:
            raise ImageValidationError(
                f"Expected tensor of shape {expected_shape}, got {input_tensor.shape}"
            )

        if input_tensor.dtype != np.float32:
            raise ImageValidationError(
                f"Expected tensor dtype float32, got {input_tensor.dtype}"
            )

        if not np.all(np.isfinite(input_tensor)):
            raise ImageValidationError("Input tensor contains non-finite values.")

        try:
            raw_predictions = self.model(input_tensor, training=False)
            if hasattr(raw_predictions, "numpy"):
                raw_predictions = raw_predictions.numpy()
            raw_arr = np.asarray(raw_predictions, dtype=np.float64)
        except Exception as exc:
            logger.error(f"Model prediction execution error: {exc}")
            raise ModelInferenceError("Model prediction failed during execution.") from exc

        if raw_arr.ndim != 2 or raw_arr.shape != (1, NUM_CLASSES):
            raise ModelInferenceError(
                f"Invalid model output shape {raw_arr.shape}; expected (1, {NUM_CLASSES}) "
                f"matching binary classifier contract (None, {NUM_CLASSES})."
            )

        probabilities_arr = raw_arr[0]

        if not np.all(np.isfinite(probabilities_arr)):
            raise ModelInferenceError("Model produced non-finite probability values.")

        if np.any(probabilities_arr < 0.0) or np.any(probabilities_arr > 1.0):
            raise ModelInferenceError(
                "Model output probabilities must lie within [0.0, 1.0]."
            )

        if not np.isclose(np.sum(probabilities_arr), 1.0, atol=1e-2):
            raise ModelInferenceError(
                f"Model output probabilities must sum approximately to 1.0 "
                f"(got {float(np.sum(probabilities_arr)):.4f})."
            )

        # Map strictly in fixed order: Index 0 = Fresh, Index 1 = Spoiled
        probs_dict: Dict[str, float] = {
            CLASS_NAMES[0]: float(probabilities_arr[0]),
            CLASS_NAMES[1]: float(probabilities_arr[1]),
        }

        # Identify highest-probability class
        top_idx = int(np.argmax(probabilities_arr))
        predicted_class = CLASS_NAMES[top_idx]
        confidence = float(probabilities_arr[top_idx])

        return format_freshness_output(
            predicted_class=predicted_class,
            confidence=confidence,
            probabilities=probs_dict,
            category=canonical_category,
        )

    def predict(
        self,
        image_input: Any,
        category: str = "Fruits",
    ) -> Dict[str, Any]:
        """Run complete end-to-end inference on an uploaded food image.

        Preprocesses the raw image, runs model inference, and packages
        the output according to the standard contract.

        Args:
            image_input: File path, bytes, file stream, or array.
            category: Food category ('Fruits', 'Vegetables').

        Returns:
            Dict[str, Any]: FreshCheck AI standard contract dictionary.
        """
        validate_category(category)

        # Run preprocessing
        tensor_input, _ = preprocess_image(
            image_input=image_input,
            target_size=self.target_size,
            normalization_mode=self.normalization_mode,
        )

        # Predict using model
        return self.predict_tensor(tensor_input, category=category)


class MockInferenceEngine(FoodFreshnessInferenceEngine):
    """Isolated mock inference engine for unit/API testing ONLY.

    IMPORTANT NOTICE:
        This test double must ONLY be used in isolated unit/API tests when
        running without the trained .keras weights. It must NEVER be used as
        a replacement for real model inference in production.
    """

    def __init__(
        self,
        target_size: Tuple[int, int] = DEFAULT_TARGET_SIZE,
        normalization_mode: NormalizationMode = DEFAULT_NORMALIZATION_MODE,
        simulated_class: str = "Fresh",
    ) -> None:
        """Initialize isolated mock engine for binary unit testing."""
        if simulated_class not in CLASS_NAMES:
            raise ValueError(
                f"simulated_class must be one of {CLASS_NAMES}, got '{simulated_class}'."
            )
        self.model_path = Path("MOCK_MODEL_FOR_TESTING_ONLY")
        self.target_size = target_size
        self.normalization_mode = normalization_mode
        self.simulated_class = simulated_class
        self.model = "MOCK_INTEGRATION_TEST_OBJECT"
        logger.warning(
            "MockInferenceEngine initialized. DO NOT USE FOR ACTUAL PREDICTIONS."
        )

    def _load_model(self, compile_model: bool = False) -> None:
        """Override to bypass disk loading for integration tests."""
        pass

    def predict_tensor(
        self,
        input_tensor: np.ndarray,
        category: str = "Fruits",
    ) -> Dict[str, Any]:
        """Generate deterministic binary test probabilities for pipeline verification."""
        canonical_category = validate_category(category)

        if self.simulated_class == "Fresh":
            probs = {"Fresh": 0.96, "Spoiled": 0.04}
        else:
            probs = {"Fresh": 0.05, "Spoiled": 0.95}

        top_class = self.simulated_class
        confidence = probs[top_class]

        result = format_freshness_output(
            predicted_class=top_class,
            confidence=confidence,
            probabilities=probs,
            category=canonical_category,
        )
        # Explicit tag marking mock output for developer safety
        result["_is_mock_test"] = True
        return result
