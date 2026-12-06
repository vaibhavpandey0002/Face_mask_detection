"""Page 1: Home — Prominent Quick Status Legend & Direct Detector Launcher."""

from __future__ import annotations

import streamlit as st

from app.components.ui_theme import render_hero
from src.config import CLASS_COLORS_HEX


def _large_badge(class_key: str, text: str) -> str:
    bg_hex = CLASS_COLORS_HEX.get(class_key, CLASS_COLORS_HEX["uncertain"])
    return (
        f'<span style="display:inline-block; background-color:{bg_hex}; color:#FFFFFF; '
        f'padding:0.55rem 1.2rem; margin:0.35rem; border-radius:999px; '
        f'font-weight:700; font-size:1.02rem; letter-spacing:0.04em;">{text}</span>'
    )


def render(detect_page=None) -> None:
    render_hero(
        "Face Mask Detection System",
        "Privacy-first mask compliance detection for images, videos, and live webcam.",
    )

    st.write("")
    _, center_col, _ = st.columns([0.4, 2.2, 0.4])
    with center_col:
        badges_html = "".join(
            [
                _large_badge("with_mask", "MASK"),
                _large_badge("without_mask", "NO MASK"),
                _large_badge("mask_weared_incorrect", "INCORRECT MASK"),
                _large_badge("uncertain", "UNCERTAIN"),
            ]
        )
        st.markdown(
            f"""
            <div class="ui-card" style="padding: 2rem 2.2rem; text-align: center; border-radius: 14px;">
                <h2 style="margin: 0 0 0.5rem 0; font-size: 1.85rem; color: #0F172A;">
                    Quick Status Legend
                </h2>
                <p style="margin: 0 0 1.25rem 0; font-size: 1.08rem; color: #334155;">
                    Color is always paired with text labels:
                </p>
                <div style="margin-bottom: 0.5rem;">
                    {badges_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <style>
            div[data-testid="stButton"] > button[kind="primary"] {
                padding: 0.9rem 1.5rem;
                font-size: 1.15rem;
                font-weight: 700;
                border-radius: 10px;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        if detect_page is not None and st.button(
            "Open Detection Studio →",
            type="primary",
            width="stretch",
        ):
            st.switch_page(detect_page)
