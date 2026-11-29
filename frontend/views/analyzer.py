"""Food Analyzer View for FreshCheck AI."""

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
from frontend.config import (
    ALLOWED_IMAGE_EXTENSIONS,
    CATEGORY_ICONS,
    MAX_IMAGE_SIZE_MB,
    STORAGE_CONDITIONS,
    SUPPORTED_CATEGORIES,
)
from frontend.database import add_history_record
from frontend.model_inference import run_model_inference


def render_analyzer_view(
    api_client: FreshCheckAPIClient,
    on_analysis_success: Callable[[Dict[str, Any], Image.Image], None],
) -> None:
    """Render the Food Analyzer page with image input and optional metadata fields."""
    st.markdown(
        """
        <div style="margin-bottom: 1.2rem;">
            <h2 style="font-weight: 800; margin-bottom: 0.2rem; color: var(--fc-text-primary);">🔬 Food Freshness Analyzer</h2>
            <p style="color: var(--fc-text-muted); font-size: 0.95rem; margin-top: 0;">
                Capture or upload an image of your fruit or vegetable sample, calibrate optional storage telemetry, and receive real-time neural classification.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Input method selection: File Upload vs Camera
    input_method = st.radio(
        "Select Image Input Mode",
        options=["📁 Upload Image File", "📷 Live Camera Capture"],
        horizontal=True,
        label_visibility="collapsed",
    )

    image_bytes: Optional[bytes] = None
    image_filename = "food_scan.jpg"
    pil_image: Optional[Image.Image] = None

    col_img, col_meta = st.columns([1, 1], gap="large")

    with col_img:
        st.markdown("<h4 style='font-weight: 700; margin-bottom: 0.6rem; color: var(--fc-text-primary);'>1. Food Image</h4>", unsafe_allow_html=True)

        if "Upload" in input_method:
            uploaded_file = st.file_uploader(
                "Upload a high-resolution food photo",
                type=ALLOWED_IMAGE_EXTENSIONS,
                help=f"Supported formats: JPG, PNG, WEBP. Max size: {MAX_IMAGE_SIZE_MB}MB.",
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
                        st.error("Uploaded file could not be read as an image. Please try another file.")
        else:
            camera_file = st.camera_input("Take a photo of the food item")
            if camera_file is not None:
                image_bytes = camera_file.getvalue()
                image_filename = "camera_capture.jpg"
                try:
                    pil_image = Image.open(io.BytesIO(image_bytes))
                except Exception:
                    st.error("Captured frame could not be decoded. Please retry.")

        # Preview container
        if pil_image is not None:
            st.image(pil_image, caption=f"Selected: {image_filename} ({pil_image.size[0]}x{pil_image.size[1]}px)", use_container_width=True)
            st.success("✅ Image validated & ready for analysis")
        else:
            st.info("💡 Please upload an image or capture via camera to continue.")

    with col_meta:
        st.markdown("<h4 style='font-weight: 700; margin-bottom: 0.6rem; color: var(--fc-text-primary);'>2. Food Category & Telemetry</h4>", unsafe_allow_html=True)

        # 1. Food Category Dropdown (Required)
        category_options = SUPPORTED_CATEGORIES
        selected_category = st.selectbox(
            "Food Category *",
            options=category_options,
            format_func=lambda x: f"{CATEGORY_ICONS.get(x, '🥗')} {x}",
            help="Select produce variety (Apple, Banana, Cucumber, Orange, Potato, Tomato) to calibrate freshness assessment.",
        )

        st.markdown("<hr style='margin: 1rem 0; border: none; border-top: 1px solid var(--fc-border);'/>", unsafe_allow_html=True)
        st.markdown("<div style='font-size: 0.85rem; font-weight: 700; text-transform: uppercase; color: var(--fc-text-muted); letter-spacing: 0.05em; margin-bottom: 0.6rem;'>Optional Storage Conditions</div>", unsafe_allow_html=True)

        # 2. Optional Temperature Input
        specify_temp = st.checkbox("Specify storage / ambient temperature", value=False)
        temperature_val: Optional[float] = None
        if specify_temp:
            temperature_val = st.number_input(
                "Temperature (°C)",
                min_value=-30.0,
                max_value=55.0,
                value=4.0,
                step=0.5,
                format="%.1f",
                help="Observed refrigerator or ambient storage temperature.",
            )

        # 3. Optional Storage Condition
        specify_cond = st.checkbox("Specify storage environment", value=False)
        storage_cond_val: Optional[str] = None
        if specify_cond:
            storage_cond_val = st.selectbox(
                "Storage Condition",
                options=STORAGE_CONDITIONS,
                index=0,
            )

        # 4. Optional Storage Duration
        specify_dur = st.checkbox("Specify storage duration", value=False)
        duration_days: Optional[float] = None
        duration_hours: Optional[float] = None
        if specify_dur:
            dur_col1, dur_col2 = st.columns([2, 1])
            with dur_col1:
                dur_number = st.number_input(
                    "Duration",
                    min_value=0.1,
                    max_value=365.0,
                    value=2.0,
                    step=0.5,
                )
            with dur_col2:
                dur_unit = st.selectbox("Unit", options=["Days", "Hours"])

            if dur_unit == "Days":
                duration_days = float(dur_number)
            else:
                duration_hours = float(dur_number)

    st.markdown("<hr style='margin: 1.5rem 0; border: none; border-top: 1px solid var(--fc-border);'/>", unsafe_allow_html=True)

    # Submission Action
    is_busy = st.session_state.get("is_analyzing", False)

    col_submit, _ = st.columns([1, 1])
    with col_submit:
        analyze_clicked = st.button(
            "🔍 Analyze Food Freshness",
            type="primary",
            use_container_width=True,
            disabled=(image_bytes is None or is_busy),
        )

    if analyze_clicked and not is_busy:
        if image_bytes is None or pil_image is None:
            st.warning("⚠️ Please provide an image before submitting.")
            return

        # Frontend validation: restrict exclusively to supported produce categories
        if selected_category not in SUPPORTED_CATEGORIES:
            st.error(
                f"❌ Unsupported category '{selected_category}'. "
                f"FreshCheck AI currently supports only: {', '.join(SUPPORTED_CATEGORIES)}."
            )
            return

        st.session_state["is_analyzing"] = True
        token = get_auth_token()

        with st.spinner("🤖 Evaluating surface optical features and spoilage patterns..."):
            response: Optional[Dict[str, Any]] = None

            # First, attempt inference via FastAPI backend
            try:
                response = api_client.predict(
                    image_bytes=image_bytes,
                    filename=image_filename,
                    category=selected_category,
                    temperature_celsius=temperature_val,
                    storage_condition=storage_cond_val,
                    storage_duration_days=duration_days,
                    storage_duration_hours=duration_hours,
                    token=token,
                )
            except BackendConnectionError:
                # Backend server is offline; run direct machine learning inference locally
                local_inf = run_model_inference(pil_image, selected_category)

                if local_inf.get("status") == "model_unavailable":
                    st.session_state["is_analyzing"] = False
                    st.markdown(
                        f"""
                        <div style="background: rgba(245, 158, 11, 0.1); border: 1px solid #F59E0B; border-radius: 8px; padding: 1.2rem; margin: 1rem 0;">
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
                        "category": selected_category,
                        "metadata": {
                            "temperature_celsius": temperature_val,
                            "storage_condition": storage_cond_val,
                            "storage_duration_days": duration_days,
                            "storage_duration_hours": duration_hours,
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

                notes = None
                if temperature_val is not None or storage_cond_val:
                    notes = f"Temp: {temperature_val}°C, Env: {storage_cond_val}"

                try:
                    add_history_record(
                        user_id=user_id,
                        food_category=selected_category,
                        prediction_result=response["predicted_class"],
                        confidence=response["confidence"],
                        image_filename=image_filename,
                        notes=notes,
                    )
                except Exception:
                    pass

                st.session_state["last_image"] = pil_image
                st.session_state["last_filename"] = image_filename
                st.session_state["is_analyzing"] = False
                on_analysis_success(response, pil_image)
                st.rerun()

    # Explicit Safety Disclaimer
    render_safety_disclaimer()
