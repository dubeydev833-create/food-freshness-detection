"""Prediction API route for FreshCheck AI (Phase 2, 3, & 4)."""

import logging
import sqlite3
from typing import Optional
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    status,
)

from backend.config import settings
from backend.database import get_db
from backend.schemas.prediction import (
    FoodMetadataResponse,
    PredictionResponse,
    Probabilities,
)
from backend.services.history_service import save_prediction
from backend.services.inference_service import (
    InferenceService,
    get_inference_service,
)
from backend.services.validation_service import (
    validate_category_input,
    validate_duration_inputs,
    validate_image_file,
    validate_temperature_input,
)
from image_processing.exceptions import (
    ImageFormatError,
    ImageReadError,
    ImageSizeError,
    ImageValidationError,
    MetadataValidationError,
    ModelInferenceError,
    ModelNotFoundError,
)

logger = logging.getLogger("FreshCheckAI.PredictRoute")
router = APIRouter(tags=["Prediction"])


@router.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict Food Freshness",
    description=(
        "Accepts a food image and optional storage metadata, evaluates freshness using "
        "Member 2's inference engine and Member 1's binary MobileNetV2 model, and returns "
        "predictions across Fresh (index 0) and Spoiled (index 1) classes."
    ),
)
async def predict_freshness(
    file: UploadFile = File(
        ...,
        description="Food image file (JPEG, PNG, WEBP, max 10MB)",
    ),
    category: str = Form(
        ...,
        description="Food category ('Fruits', 'Vegetables')",
    ),
    temperature_celsius: Optional[str] = Form(
        None,
        description="Optional storage/ambient temperature in Celsius (-40°C to 60°C)",
    ),
    storage_condition: Optional[str] = Form(
        None,
        description="Optional storage condition (e.g. 'Refrigerated', 'Room Temperature')",
    ),
    storage_duration_days: Optional[str] = Form(
        None,
        description="Optional storage duration in days (cannot be combined with storage_duration_hours)",
    ),
    storage_duration_hours: Optional[str] = Form(
        None,
        description="Optional storage duration in hours (cannot be combined with storage_duration_days)",
    ),
    inference_service: InferenceService = Depends(get_inference_service),
    db: sqlite3.Connection = Depends(get_db),
) -> PredictionResponse:
    """Predict food freshness from uploaded image and optional metadata with comprehensive validation."""
    # 1. Read uploaded file content
    contents = await file.read()

    # 2. Comprehensive image validation (format, size, magic bytes, PIL decode, executable rejection)
    validate_image_file(
        contents=contents,
        filename=file.filename,
        content_type=file.content_type,
    )

    # 3. Category validation (canonicalization to Fruits, Vegetables)
    canonical_category = validate_category_input(category)

    # 4. Temperature range validation (-40 to 60 C)
    validated_temp = validate_temperature_input(temperature_celsius)

    # 5. Duration validation (numeric, non-negative, mutually exclusive days/hours)
    validated_days, validated_hours = validate_duration_inputs(
        storage_duration_days=storage_duration_days,
        storage_duration_hours=storage_duration_hours,
    )

    # Clean optional storage condition
    clean_condition = storage_condition.strip() if storage_condition and storage_condition.strip() else None

    # 6. Execute inference via Member 2's pipeline
    try:
        analysis_result = inference_service.predict(
            image_bytes=contents,
            category=canonical_category,
            temperature_celsius=validated_temp,
            storage_condition=clean_condition,
            storage_duration_days=validated_days,
            storage_duration_hours=validated_hours,
        )
    except ModelNotFoundError as exc:
        logger.error(f"Model missing: {exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Inference model is currently unavailable.",
        ) from exc
    except (ImageFormatError, ImageSizeError, ImageValidationError, ImageReadError) as exc:
        logger.warning(f"Image processing error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Image validation failed. Please upload a valid food image.",
        ) from exc
    except MetadataValidationError as exc:
        logger.warning(f"Metadata validation error: {exc}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid food metadata: {exc}",
        ) from exc
    except ModelInferenceError as exc:
        logger.error(f"Inference execution failed: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Model inference execution failed.",
        ) from exc
    except Exception as exc:
        logger.error(f"Unexpected prediction failure: {exc}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed due to an unexpected internal error.",
        ) from exc

    # 7. Format response strictly according to binary API contract
    meta_dict = analysis_result.get("metadata") or {}
    metadata_response = FoodMetadataResponse(
        temperature_celsius=meta_dict.get("temperature_celsius"),
        storage_condition=meta_dict.get("storage_condition"),
        storage_duration_days=meta_dict.get("storage_duration_days"),
        storage_duration_hours=meta_dict.get("storage_duration_hours"),
    )

    probs = analysis_result["probabilities"]
    probabilities_response = Probabilities(
        Fresh=probs["Fresh"],
        Spoiled=probs["Spoiled"],
    )

    # 8. Persist to SQLite prediction history - images are NEVER stored
    formatted_duration = None
    if metadata_response.storage_duration_days is not None:
        formatted_duration = f"{metadata_response.storage_duration_days} days"
    elif metadata_response.storage_duration_hours is not None:
        formatted_duration = f"{metadata_response.storage_duration_hours} hours"

    try:
        save_prediction(
            conn=db,
            category=analysis_result["category"],
            predicted_class=analysis_result["predicted_class"],
            confidence=analysis_result["confidence"],
            temperature_celsius=metadata_response.temperature_celsius,
            storage_condition=metadata_response.storage_condition,
            storage_duration=formatted_duration,
            storage_duration_days=metadata_response.storage_duration_days,
            storage_duration_hours=metadata_response.storage_duration_hours,
            message="Image-based freshness prediction completed.",
        )
    except Exception as exc:
        # Prediction succeeded; log history failure without breaking user response
        logger.warning(f"Failed to record prediction in history: {exc}")

    return PredictionResponse(
        success=True,
        category=analysis_result["category"],
        predicted_class=analysis_result["predicted_class"],
        confidence=analysis_result["confidence"],
        probabilities=probabilities_response,
        metadata=metadata_response,
        message="Image-based freshness prediction completed.",
    )
