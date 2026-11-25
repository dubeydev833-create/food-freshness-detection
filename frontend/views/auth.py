"""Authentication View for FreshCheck AI (Sign In & Sign Up)."""

from typing import Any, Callable, Dict, Optional
import streamlit as st

from frontend.api_client import (
    AuthenticationError,
    BackendAPIError,
    BackendConnectionError,
    BackendTimeoutError,
    FreshCheckAPIClient,
)
from frontend.auth_utils import set_auth_session, validate_email, validate_password
from frontend.theme import get_brand_logo_html


def render_auth_view(
    api_client: FreshCheckAPIClient,
    on_login_success: Callable[[], None],
) -> None:
    """Render modern, segmented Sign In and Sign Up authentication page."""
    # Centered authentication container
    _, center_col, _ = st.columns([1, 2, 1])

    with center_col:
        st.markdown(
            f"""
            <div style="text-align: center; margin-bottom: 1.5rem;">
                <div style="display: inline-block;">
                    {get_brand_logo_html(size_rem=1.8, show_tagline=True)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Mode Selector: Sign In vs Sign Up
        if "auth_mode" not in st.session_state:
            st.session_state["auth_mode"] = "Sign In"

        auth_mode = st.radio(
            "Authentication Mode",
            options=["Sign In", "Sign Up"],
            index=0 if st.session_state["auth_mode"] == "Sign In" else 1,
            horizontal=True,
            label_visibility="collapsed",
        )
        st.session_state["auth_mode"] = auth_mode

        st.markdown("<div style='height: 0.8rem;'></div>", unsafe_allow_html=True)

        # ====================================================================
        # SIGN IN FORM
        # ====================================================================
        if auth_mode == "Sign In":
            st.markdown(
                """
                <div class="fc-card" style="padding: 1.8rem 2rem;">
                    <h3 style="margin-top: 0; margin-bottom: 0.2rem; font-weight: 800;">Welcome Back</h3>
                    <p style="color: var(--fc-text-muted); font-size: 0.9rem; margin-bottom: 1.2rem;">
                        Sign in to access your personalized scan history and food quality telemetry.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.form("signin_form", clear_on_submit=False):
                email = st.text_input(
                    "Email Address",
                    placeholder="name@company.com",
                    help="Your registered account email.",
                )

                show_pw = st.checkbox("Show password", key="signin_show_pw")
                password = st.text_input(
                    "Password",
                    type="default" if show_pw else "password",
                    placeholder="••••••••",
                )

                submit_login = st.form_submit_button(
                    "Sign In to FreshCheck AI",
                    use_container_width=True,
                    type="primary",
                )

            if submit_login:
                is_valid_email, email_err = validate_email(email)
                if not is_valid_email:
                    st.error(f"⚠️ {email_err}")
                elif not password:
                    st.error("⚠️ Please enter your account password.")
                else:
                    with st.spinner("Authenticating credentials with FreshCheck AI service..."):
                        try:
                            auth_resp = api_client.login(email=email, password=password)
                            token = auth_resp.get("access_token", "")
                            user = auth_resp.get("user", {"name": email.split("@")[0], "email": email})

                            set_auth_session(token=token, user=user)
                            st.success(f"✅ Welcome back, {user.get('name', 'User')}!")
                            on_login_success()
                            st.rerun()

                        except AuthenticationError as exc:
                            st.error(f"❌ {exc.detail}")
                        except BackendConnectionError:
                            st.error("⚠️ Unable to connect to authentication service. Please ensure the backend is active.")
                        except BackendTimeoutError:
                            st.error("⏳ Sign in request timed out. Please try again.")
                        except BackendAPIError as exc:
                            st.error(f"❌ Authentication failed (HTTP {exc.status_code}): {exc.detail}")
                        except Exception as exc:
                            st.error(f"⚠️ Unexpected error: {exc}")

            # Forgot Password Expander
            with st.expander("Forgot your password?"):
                st.markdown(
                    """
                    <p style="font-size: 0.88rem; color: var(--fc-text-muted); margin-bottom: 0.6rem;">
                        To reset your password, contact your workspace administrator or request a password reset email.
                    </p>
                    """,
                    unsafe_allow_html=True,
                )
                reset_email = st.text_input("Enter your account email for reset instructions", key="reset_email_input")
                if st.button("Send Reset Link", key="btn_send_reset"):
                    valid_e, err_e = validate_email(reset_email)
                    if valid_e:
                        st.info(f"📧 If an account exists for {reset_email}, reset instructions will be sent.")
                    else:
                        st.error(err_e)

        # ====================================================================
        # SIGN UP FORM
        # ====================================================================
        else:
            st.markdown(
                """
                <div class="fc-card" style="padding: 1.8rem 2rem;">
                    <h3 style="margin-top: 0; margin-bottom: 0.2rem; font-weight: 800;">Create Account</h3>
                    <p style="color: var(--fc-text-muted); font-size: 0.9rem; margin-bottom: 1.2rem;">
                        Join FreshCheck AI to analyze food freshness and track quality records.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            with st.form("signup_form", clear_on_submit=False):
                full_name = st.text_input(
                    "Full Name",
                    placeholder="Jane Doe",
                    help="Your name as it will appear in your profile.",
                )

                email = st.text_input(
                    "Email Address",
                    placeholder="jane@example.com",
                    help="We'll use this for secure account access.",
                )

                show_pw_signup = st.checkbox("Show passwords", key="signup_show_pw")
                password = st.text_input(
                    "Password (min. 8 characters, letters & numbers)",
                    type="default" if show_pw_signup else "password",
                    placeholder="••••••••",
                )

                confirm_password = st.text_input(
                    "Confirm Password",
                    type="default" if show_pw_signup else "password",
                    placeholder="••••••••",
                )

                submit_signup = st.form_submit_button(
                    "Create Account",
                    use_container_width=True,
                    type="primary",
                )

            if submit_signup:
                if not full_name.strip():
                    st.error("⚠️ Full name is required.")
                else:
                    is_valid_email, email_err = validate_email(email)
                    if not is_valid_email:
                        st.error(f"⚠️ {email_err}")
                    else:
                        is_valid_pw, pw_err = validate_password(password, confirm_password)
                        if not is_valid_pw:
                            st.error(f"⚠️ {pw_err}")
                        else:
                            with st.spinner("Creating your FreshCheck AI account..."):
                                try:
                                    resp = api_client.signup(
                                        full_name=full_name,
                                        email=email,
                                        password=password,
                                    )
                                    st.success("🎉 Account created successfully! Please sign in with your credentials.")
                                    st.session_state["auth_mode"] = "Sign In"
                                    st.rerun()

                                except BackendAPIError as exc:
                                    st.error(f"❌ {exc.detail}")
                                except BackendConnectionError:
                                    st.error("⚠️ Unable to connect to authentication service. Please ensure the backend is active.")
                                except BackendTimeoutError:
                                    st.error("⏳ Registration timed out. Please try again.")
                                except Exception as exc:
                                    st.error(f"⚠️ Unexpected error: {exc}")
