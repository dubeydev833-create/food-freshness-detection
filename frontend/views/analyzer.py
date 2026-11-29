"""Food Analyzer View for FreshCheck AI.

Focused, streamlined user interface for AI produce freshness detection.
Exclusively accepts image input (Upload / Live Camera) and delivers real-time
Fresh vs. Spoiled neural classifications without manual category selection or telemetry.
"""

import io
from typing import Any, Callable, Dict, Optional
from PIL import Image
import streamlit as st

from frontend.api_client import (
    BackendAPIError,
    BackendConnectionError,
    BackendTimeoutError,
    FreshCheckAPIClient,
)
from frontend.auth_utils import get_auth_token, get_current_user
from frontend.components.modals import render_safety_disclaimer
from frontend.config import ALLOWED_IMAGE_EXTENSIONS, MAX_IMAGE_SIZE_MB
from frontend.database import add_history_record
from frontend.model_inference import run_model_inference


def detect_produce_category(filename: Optional[str]) -> str:
    """Infer produce category from image filename if recognized, defaulting to Produce."""
    if not filename:
        return "Produce"
    fn = filename.lower()
    for cat in ("Apple", "Banana", "Cucumber", "Orange", "Potato", "Tomato"):
        if cat.lower() in fn:
            return cat
    return "Produce"


def render_analyzer_view(
    api_client: FreshCheckAPIClient,
    on_analysis_success: Callable[[Dict[str, Any], Image.Image], None],
) -> None:
    """Render the full-width Food Freshness Analyzer page."""
    # Centered container for professional SaaS presentation
    _, main_col, _ = st.columns([0.3, 4.4, 0.3])

    with main_col:
        st.markdown(
            """
            <div style="margin-bottom: 1.5rem;">
                <h2 style="font-weight: 800; margin-bottom: 0.3rem; color: var(--fc-text-primary);">
                    🔬 Food Freshness Analyzer
                </h2>
                <p style="color: var(--fc-text-muted); font-size: 0.95rem; margin-top: 0; line-height: 1.5;">
                    Upload or capture a photo of your produce sample to run instantaneous computer vision freshness assessment.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Input method selector: Upload vs Camera
        input_method = st.radio(
            "Select Image Input Mode",
            options=["📁 Upload Image File", "📷 Live Camera Capture"],
            horizontal=True,
            label_visibility="collapsed",
        )

        image_bytes: Optional[bytes] = None
        image_filename = "food_scan.jpg"
        pil_image: Optional[Image.Image] = None

        st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)

        # Full-width Food Image Area
        if "Upload" in input_method:
            uploaded_file = st.file_uploader(
                "Choose a high-resolution produce photo (JPG, PNG, WEBP)",
                type=ALLOWED_IMAGE_EXTENSIONS,
                help=f"Supported image formats: JPG, PNG, WEBP. Maximum file size: {MAX_IMAGE_SIZE_MB}MB.",
            )
            if uploaded_file is not None:
                file_size_mb = uploaded_file.size / (1024 * 1024)
                if file_size_mb > MAX_IMAGE_SIZE_MB:
                    st.error(f"File size ({file_size_mb:.1f}MB) exceeds the {MAX_IMAGE_SIZE_MB}MB limit.")
                else:
                    image_bytes = uploaded_file.getvalue()
                    image_filename = uploaded_file.name
                    try:
                        pil_image = Image.open(io.BytesIO(image_bytes))
                    except Exception:
                        st.error("Uploaded file could not be decoded as an image. Please choose another file.")
        else:
            camera_file = st.camera_input("Take a photo of the produce sample")
            if camera_file is not None:
                image_bytes = camera_file.getvalue()
                image_filename = "camera_capture.jpg"
                try:
                    pil_image = Image.open(io.BytesIO(image_bytes))
                except Exception:
                    st.error("Captured frame could not be read. Please try again.")

        # Large Clean Image Preview Area
        if pil_image is not None:
            st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
            st.image(
                pil_image,
                caption=f"Selected: {image_filename} ({pil_image.size[0]} × {pil_image.size[1]}px)",
                use_container_width=True,
            )
            st.success("✅ Image validated & ready for analysis")

        st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)

        # Full-Width Analyze Button
        is_busy = st.session_state.get("is_analyzing", False)

        analyze_clicked = st.button(
            "🔍 Analyze Food Freshness",
            type="primary",
            use_container_width=True,
            disabled=(image_bytes is None or is_busy),
        )

        if analyze_clicked and not is_busy:
            if image_bytes is None or pil_image is None:
                st.warning("⚠️ Please upload an image or capture via camera before analyzing.")
                return

            detected_category = detect_produce_category(image_filename)
            st.session_state["is_analyzing"] = True
            token = get_auth_token()

            with st.spinner("🤖 Evaluating surface optical features and spoilage patterns..."):
                response: Optional[Dict[str, Any]] = None

                # 1. Attempt inference via FastAPI backend
                try:
                    response = api_client.predict(
                        image_bytes=image_bytes,
                        filename=image_filename,
                        category=detected_category,
                        token=token,
                    )
                except BackendConnectionError:
                    # 2. Backend server is offline; run direct machine learning inference locally
                    local_inf = run_model_inference(pil_image, detected_category)

                    if local_inf.get("status") == "model_unavailable":
                        st.session_state["is_analyzing"] = False
                        st.markdown(
                            f"""
                            <div style="background: rgba(245, 158, 11, 0.1); border: 1px solid #F59E0B; border-radius: 8px; padding: 1.2rem; margin: 1.2rem 0;">
                                <div style="display: flex; align-items: center; gap: 0.5rem; margin-bottom: 0.5rem;">
                                    <span style="font-size: 1.3rem;">⚠️</span>
                                    <h4 style="color: #F59E0B; margin: 0; font-weight: 700;">Trained Model Weights Not Found</h4>
                                </div>
                                <p style="color: var(--fc-text-body); margin: 0; font-size: 0.92rem; line-height: 1.5;">
                                    FreshCheck AI enforces strict machine learning integrity and will not fabricate artificial or simulated predictions.
                                    No trained model file was detected in the <code>models/</code> directory.
                                </p>
                                <div style="margin-top: 0.8rem; font-size: 0.85rem; color: var(--fc-text-muted);">
                                    <strong>To enable live neural network inference:</strong> Place your trained deep learning weights file at 
                                    <code>models/freshcheck_model.keras</code> or <code>models/best_model.h5</code>.
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        return
                    elif local_inf.get("status") == "error":
                        st.session_state["is_analyzing"] = False
                        st.error(f"❌ Local model inference error: {local_inf.get('message')}")
                        return
                    else:
                        response = {
                            "predicted_class": local_inf["predicted_class"],
                            "confidence": local_inf["confidence"],
                            "probabilities": local_inf["probabilities"],
                            "category": detected_category,
                            "metadata": {
                                "category": detected_category,
                            },
                        }

                except BackendTimeoutError:
                    st.session_state["is_analyzing"] = False
                    st.error("⏳ Analysis request timed out. Please try again.")
                    return
                except BackendAPIError as exc:
                    st.session_state["is_analyzing"] = False
                    st.error(f"❌ Analysis failed: {exc.detail}")
                    return
                except Exception as exc:
                    st.session_state["is_analyzing"] = False
                    st.error(f"⚠️ Unexpected error: {exc}")
                    return

                if response is not None:
                    # Save evaluation to SQLite database
                    current_user = get_current_user()
                    user_id = current_user.get("id", 1) if current_user else 1

                    try:
                        add_history_record(
                            user_id=user_id,
                            food_category=detected_category,
                            prediction_result=response["predicted_class"],
                            confidence=response["confidence"],
                            image_filename=image_filename,
                            notes="Optical surface scan",
                        )
                    except Exception:
                        pass

                    st.session_state["last_image"] = pil_image
                    st.session_state["last_filename"] = image_filename
                    st.session_state["is_analyzing"] = False
                    on_analysis_success(response, pil_image)
                    st.rerun()

        # Explicit Safety Disclaimer
        st.markdown("<div style='height: 1.2rem;'></div>", unsafe_allow_html=True)
        render_safety_disclaimer()
