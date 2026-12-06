"""Page 5: About & Privacy — Dataset Attribution, Architecture & Ethics."""

from __future__ import annotations

from pathlib import Path
import streamlit as st

from app.components.ui_theme import render_hero
from src.config import DATASET_LICENSE, DATASET_NAME, PROJECT_ROOT


def render() -> None:
    render_hero(
        "About & Privacy Charter",
        "Transparent dataset attribution, architecture overview, and strict zero-tracking ethics.",
    )

    pdf_path = PROJECT_ROOT / "docs" / "Face_Mask_Detection_Project_Documentation.pdf"
    if pdf_path.is_file():
        st.download_button(
            label="Download Complete Project Documentation (PDF)",
            data=pdf_path.read_bytes(),
            file_name="Face_Mask_Detection_Project_Documentation.pdf",
            mime="application/pdf",
            type="primary",
        )
        st.write("")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            f"""
            <div class="ui-card">
                <h3>Dataset &amp; License</h3>
                <ul>
                    <li><strong>Source:</strong> Kaggle — <code>{DATASET_NAME}</code></li>
                    <li><strong>License:</strong> {DATASET_LICENSE}</li>
                    <li><strong>Classes:</strong> <code>with_mask</code>, <code>without_mask</code>, <code>mask_weared_incorrect</code></li>
                    <li><strong>Anti-Leakage Splitting:</strong> Grouped by original image ID (70% Train / 15% Val / 15% Test) before cropping faces.</li>
                </ul>
            </div>
            <div class="ui-card">
                <h3>Two-Stage Pipeline</h3>
                <ul>
                    <li><strong>Stage 1:</strong> OpenCV YuNet ONNX CNN locates faces robustly across masked and angled poses.</li>
                    <li><strong>Stage 2:</strong> Fine-tuned CNN classifies 224×224 face crops and outputs calibrated softmax probabilities.</li>
                    <li><strong>Explainability:</strong> Grad-CAM overlays highlight nose, mouth, and mask boundaries.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="ui-card">
                <h3>Privacy-by-Design Guarantees</h3>
                <ul>
                    <li><strong>No Face Recognition:</strong> No identity embeddings, biometric templates, or person matching.</li>
                    <li><strong>No Saved Uploads or Frames:</strong> Images, video frames, and face crops exist strictly in volatile RAM and are discarded right after inference.</li>
                    <li><strong>Explicit Camera Consent:</strong> Live webcam mode stays locked until you read the notice and click <em>Start Camera</em>.</li>
                    <li><strong>Anonymous Reporting:</strong> Downloadable CSV/JSON/MD reports store only numeric class counts and confidence scores.</li>
                </ul>
            </div>
            <div class="ui-card">
                <h3>Known Limitations &amp; Responsible Use</h3>
                <ul>
                    <li>Severe low light, extreme side profiles, or hands/scarves covering the nose and mouth can cause ambiguity — use the <em>Confidence Threshold</em> slider to flag uncertain predictions for human review.</li>
                    <li>Designed strictly for anonymous aggregate safety compliance, never automated punitive enforcement.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
