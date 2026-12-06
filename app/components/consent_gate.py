"""
Webcam Consent Notice Gate.

Ensures explicit user consent is acknowledged BEFORE any camera stream or
snapshot widget is rendered or accessed.
"""

from __future__ import annotations

import streamlit as st


def require_webcam_consent() -> bool:
    """
    Display a clear privacy notice and require explicit user confirmation
    before activating the camera. Returns True only if consent is granted.
    """
    if "webcam_consent_granted" not in st.session_state:
        st.session_state["webcam_consent_granted"] = False

    if st.session_state["webcam_consent_granted"]:
        col1, col2 = st.columns([4, 1])
        with col1:
            st.info(
                "Privacy Active: Live camera frames are processed strictly in RAM "
                "and never saved or used for identity recognition."
            )
        with col2:
            if st.button("Revoke Consent", width="stretch"):
                st.session_state["webcam_consent_granted"] = False
                st.rerun()
        return True

    st.markdown(
        """
        <div class="ui-card">
            <h4>Camera Privacy &amp; Consent Notice</h4>
            <ul>
                <li><strong>No Face Recognition:</strong> Only mask status (Mask / No Mask / Incorrect) is estimated.</li>
                <li><strong>No Storage:</strong> Camera frames are analyzed in memory and discarded immediately.</li>
                <li><strong>Anonymous Counts Only:</strong> Only numeric class tallies are kept in this browser session.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    agreed = st.checkbox(
        "I understand and consent to starting the camera for RAM-only mask detection.",
        key="webcam_consent_checkbox",
    )
    if st.button("Start Camera", type="primary", disabled=not agreed):
        st.session_state["webcam_consent_granted"] = True
        st.rerun()
    return False
