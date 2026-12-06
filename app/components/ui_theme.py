"""
Clean & Modern White + Dark Blue Theme and Accessible Components.

Design principles:
  - High-contrast Navy (#0F172A / #1E3A8A) + Crisp White (#FFFFFF) & Slate (#F8FAFC)
  - Semantic status badges ALWAYS pair color with uppercase text labels
    (never color alone).
  - Responsive cards and readable typography across desktop and tablet screens.
"""

from __future__ import annotations

import streamlit as st

from src.config import CLASS_COLORS_HEX


def inject_custom_css() -> None:
    """Inject accessible, responsive White & Dark Blue styling."""
    st.markdown(
        """
        <style>
        /* Main canvas & typography */
        .stApp {
            background-color: #FFFFFF;
            color: #0F172A;
            font-size: 16px;
        }
        /* Dark Blue Sidebar */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F172A 0%, #1E3A8A 100%);
            color: #FFFFFF;
        }
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3,
        section[data-testid="stSidebar"] span[data-testid="stSidebarNavLink"] *,
        section[data-testid="stSidebar"] a,
        section[data-testid="stSidebar"] .privacy-pill,
        section[data-testid="stSidebar"] .privacy-pill * {
            color: #F8FAFC !important;
        }
        /* Keep sidebar selectbox text dark & crisp on its white background */
        section[data-testid="stSidebar"] div[data-baseweb="select"],
        section[data-testid="stSidebar"] div[data-baseweb="select"] * {
            color: #0F172A !important;
        }
        section[data-testid="stSidebar"] div[data-baseweb="select"] svg {
            fill: #0F172A !important;
        }
        /* Hero Header Banner */
        .hero-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 100%);
            color: #FFFFFF;
            padding: 1.5rem 1.75rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.12);
        }
        .hero-banner h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.75rem;
            color: #FFFFFF;
        }
        .hero-banner p {
            margin: 0;
            font-size: 1rem;
            color: #E2E8F0;
        }
        /* Info Cards */
        .ui-card {
            background-color: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.9rem;
        }
        .ui-card h3, .ui-card h4 {
            color: #0F172A;
            margin-top: 0;
        }
        /* Accessible Semantic Status Badges (Color + Text Label) */
        .status-badge {
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.82rem;
            letter-spacing: 0.03em;
            color: #FFFFFF;
        }
        /* Empty State Box */
        .empty-state-box {
            border: 2px dashed #94A3B8;
            border-radius: 12px;
            background-color: #F8FAFC;
            padding: 2.25rem 1.5rem;
            text-align: center;
            color: #334155;
        }
        /* Privacy Pill */
        .privacy-pill {
            background-color: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.25);
            border-radius: 8px;
            padding: 0.6rem 0.75rem;
            font-size: 0.85rem;
            margin-top: 0.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    """Render a consistent Dark Blue page header banner."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_badge(class_key: str, display_label: str, suffix: str = "") -> str:
    """Return accessible HTML pill with semantic color AND text label."""
    bg_hex = CLASS_COLORS_HEX.get(class_key, CLASS_COLORS_HEX["uncertain"])
    text = f"{display_label}{suffix}"
    return f'<span class="status-badge" style="background-color:{bg_hex};">{text}</span>'
