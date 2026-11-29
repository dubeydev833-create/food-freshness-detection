"""Machine Learning Model Inference Engine for FreshCheck AI.

Provides image preprocessing, trained model loading (TensorFlow/Keras/ONNX),
binary classification (Fresh vs Spoiled), and confidence score calculation.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from PIL import Image

from frontend.config import FRESHNESS_CLASSES, SUPPORTED_CATEGORIES

logger = logging.getLogger("FreshCheckAI.ModelInference")

# Candidate locations for trained machine learning models
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_SEARCH_PATHS = [
    PROJECT_ROOT / "models" / "freshcheck_model.keras",
    PROJECT_ROOT / "models" / "best_model.h5",
    PROJECT_ROOT / "models" / "model.keras",
    PROJECT_ROOT / "models" / "model.h5",
    PROJECT_ROOT / "model.keras",
    PROJECT_ROOT / "model.h5",
]

# Cached model instance
_LOADED_MODEL = None
_MODEL_PATH_USED: Optional[str] = None


def find_trained_model_path() -> Optional[Path]:
    """Search for an existing trained model file."""
    # 1. Check environment variable override
    env_path = os.getenv("MODEL_PATH")
    if env_path and Path(env_path).exists():
        return Path(env_path)

    # 2. Search default model paths
    for candidate in MODEL_SEARCH_PATHS:
        if candidate.exists():
            return candidate

    # 3. Check models/ directory for any .keras or .h5 file
    models_dir = PROJECT_ROOT / "models"
    if models_dir.exists():
        for f in models_dir.glob("*.keras"):
            return f
        for f in models_dir.glob("*.h5"):
            return f

    return None


def get_model():
    """Load and cache the trained Keras/TensorFlow model if available."""
    global _LOADED_MODEL, _MODEL_PATH_USED
    if _LOADED_MODEL is not None:
        return _LOADED_MODEL

    model_path = find_trained_model_path()
    if model_path is None:
        return None

    try:
        import tensorflow as tf
        _LOADED_MODEL = tf.keras.models.load_model(str(model_path))
        _MODEL_PATH_USED = str(model_path)
        logger.info(f"Loaded trained model from {model_path}")
        return _LOADED_MODEL
    except Exception as exc:
        logger.warning(f"Failed to load model from {model_path}: {exc}")
        return None


def preprocess_image(
    image: Image.Image,
    target_size: Tuple[int, int] = (224, 224),
) -> np.ndarray:
    """Preprocess PIL Image for deep learning model input.

    Converts image to RGB, resizes with high-quality resampling,
    scales pixel intensities to [0, 1], and expands batch dimension.
    """
    rgb_image = image.convert("RGB")
    resized_image = rgb_image.resize(target_size, Image.Resampling.LANCZOS)
    img_array = np.array(resized_image, dtype=np.float32) / 255.0
    batch_array = np.expand_dims(img_array, axis=0)
    return batch_array


def run_model_inference(
    image: Image.Image,
    food_category: Optional[str] = "Produce",
) -> Dict[str, Any]:
    """Execute food freshness prediction using the actual trained model.

    Args:
        image: Uploaded/captured PIL Image.
        food_category: Produce category ('Apple', 'Banana', etc. or 'Produce').

    Returns:
        Dict[str, Any]: Prediction results conforming strictly to binary schema.
    """
    cat_check = food_category or "Produce"
    if cat_check not in SUPPORTED_CATEGORIES and cat_check not in ("Produce", "Food Item", "Fruits", "Vegetables"):
        return {
            "status": "error",
            "message": f"Unsupported food category '{food_category}'. Must be one of {SUPPORTED_CATEGORIES}.",
        }

    model = get_model()
    if model is None:
        model_file = find_trained_model_path()
        return {
            "status": "model_unavailable",
            "message": (
                "Trained machine learning model weights file not found in 'models/'. "
                "To enable live neural network inference, place your trained '.keras' or '.h5' "
                "model into the 'models/' directory (e.g. 'models/freshcheck_model.keras')."
            ),
            "expected_classes": list(FRESHNESS_CLASSES),
            "search_paths": [str(p) for p in MODEL_SEARCH_PATHS],
        }

    try:
        # Preprocess input image
        input_tensor = preprocess_image(image)
        raw_prediction = model.predict(input_tensor)

        # Handle binary or 2-class softmax output
        if raw_prediction.shape[-1] == 1:
            # Sigmoid output [0.0 = Fresh, 1.0 = Spoiled]
            prob_spoiled = float(raw_prediction[0][0])
            prob_fresh = 1.0 - prob_spoiled
            if prob_fresh >= 0.5:
                predicted_class = "Fresh"
                confidence = prob_fresh
            else:
                predicted_class = "Spoiled"
                confidence = prob_spoiled
        else:
            # Softmax output [class 0: Fresh, class 1: Spoiled]
            probs = raw_prediction[0]
            pred_idx = int(np.argmax(probs))
            predicted_class = FRESHNESS_CLASSES[pred_idx]
            confidence = float(probs[pred_idx])
            prob_fresh = float(probs[0])
            prob_spoiled = float(probs[1])

        return {
            "status": "success",
            "predicted_class": predicted_class,
            "confidence": round(confidence, 4),
            "probabilities": {
                "Fresh": round(prob_fresh, 4),
                "Spoiled": round(prob_spoiled, 4),
            },
            "category": food_category,
            "model_path": _MODEL_PATH_USED,
        }
    except Exception as exc:
        logger.error(f"Inference error: {exc}")
        return {
            "status": "error",
            "message": f"Inference execution failed: {exc}",
        }
