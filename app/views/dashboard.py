"""Page 3: Dashboard — In-Memory Anonymous Session Analytics."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from app.components.session_state import (
    clear_session_analytics,
    get_session_runs,
    get_session_totals,
)
from app.components.ui_theme import render_hero
from src.config import CLASS_COLORS_HEX


def render() -> None:
    render_hero(
        "Anonymous Session Dashboard",
        "Live aggregate compliance metrics held strictly in browser session memory.",
    )

    totals = get_session_totals()
    runs = get_session_runs()
    total_faces = sum(totals.values())

    col_reset_l, col_reset_r = st.columns([4, 1])
    with col_reset_l:
        st.caption("Zero persistence: closing or refreshing this tab clears all counters.")
    with col_reset_r:
        if st.button("Clear Session Data", width="stretch"):
            clear_session_analytics()
            st.rerun()

    if total_faces == 0:
        st.markdown(
            """
            <div class="empty-state-box">
                <h4>No Scans Recorded in This Session Yet</h4>
                <p>Run an image, video, or webcam check on the <strong>Detect</strong> page to populate live anonymous metrics.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    mask_cnt = totals.get("with_mask", 0)
    no_mask_cnt = totals.get("without_mask", 0)
    incorrect_cnt = totals.get("mask_weared_incorrect", 0)
    uncertain_cnt = totals.get("uncertain", 0)
    compliance_pct = (100.0 * mask_cnt / total_faces) if total_faces > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Faces Scanned", total_faces)
    k2.metric("Mask Compliance Rate", f"{compliance_pct:.1f}%")
    k3.metric("Non-Compliant (No/Incorrect)", no_mask_cnt + incorrect_cnt)
    k4.metric("Scans Completed", len(runs))

    st.markdown("---")
    c_chart, c_table = st.columns([1.2, 1.3], gap="large")

    with c_chart:
        st.subheader("Class Distribution (Session Total)")
        labels = ["MASK", "NO MASK", "INCORRECT MASK", "UNCERTAIN"]
        values = [mask_cnt, no_mask_cnt, incorrect_cnt, uncertain_cnt]
        colors = [
            CLASS_COLORS_HEX["with_mask"],
            CLASS_COLORS_HEX["without_mask"],
            CLASS_COLORS_HEX["mask_weared_incorrect"],
            CLASS_COLORS_HEX["uncertain"],
        ]
        fig, ax = plt.subplots(figsize=(6, 4))
        bars = ax.bar(labels, values, color=colors)
        ax.set_ylabel("Face Count")
        ax.set_title("Anonymous Face Counts by Status")
        ax.grid(axis="y", alpha=0.25)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 0.1,
                str(val),
                ha="center",
                va="bottom",
                fontweight="bold",
            )
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c_table:
        st.subheader("Anonymous Scan History")
        df = pd.DataFrame(runs).rename(
            columns={
                "time": "Time",
                "input_mode": "Input",
                "model": "Model",
                "with_mask": "Mask",
                "without_mask": "No Mask",
                "mask_weared_incorrect": "Incorrect",
                "uncertain": "Uncertain",
                "total_faces": "Total",
            }
        )
        st.dataframe(df, width="stretch", hide_index=True)
