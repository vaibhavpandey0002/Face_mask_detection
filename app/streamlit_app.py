"""
Main Streamlit Entry Point for the Face Mask Detection System.

Run locally:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.ui_theme import inject_custom_css
from app.views import about_privacy, dashboard, detect, home, model_performance
from src.config import MODELS_DIR
from src.models.classifier import discover_trained_models

st.set_page_config(
    page_title="Face Mask Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

# Discover trained models for the sidebar selector
available_models = discover_trained_models(MODELS_DIR)

with st.sidebar:
    st.markdown("## Face Mask Guard")
    st.caption("Two-Stage Deep Learning Compliance")

    if available_models:
        selected_model_label = st.selectbox(
            "Active Classifier Model",
            options=list(available_models.keys()),
            index=0,
            key="active_classifier_model_v2",
        )
        selected_model_path = available_models[selected_model_label]
        st.caption(f"Using: **{selected_model_label}**")
    else:
        selected_model_label = None
        selected_model_path = None
        st.warning("No `.keras` models in `models/` yet.")

    st.markdown(
        """
        <div class="privacy-pill">
            <strong>Privacy Mode: ON</strong><br/>
            RAM-only processing. Zero identity tracking. No uploads saved.
        </div>
        """,
        unsafe_allow_html=True,
    )


def _page_home():
    home.render(detect_page=pg_detect)


def _page_detect():
    detect.render(selected_model_label, selected_model_path)


def _page_dashboard():
    dashboard.render()


def _page_performance():
    model_performance.render()


def _page_about():
    about_privacy.render()


pg_home = st.Page(_page_home, title="Home", icon="🏠", default=True)
pg_detect = st.Page(_page_detect, title="Detect", icon="🎯")
pg_dashboard = st.Page(_page_dashboard, title="Dashboard", icon="📊")
pg_perf = st.Page(_page_performance, title="Model Performance", icon="🧪")
pg_about = st.Page(_page_about, title="About & Privacy", icon="🔒")

nav = st.navigation([pg_home, pg_detect, pg_dashboard, pg_perf, pg_about])
nav.run()
