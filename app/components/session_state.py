"""
In-Memory Session Analytics Helper.

Stores ONLY anonymous numeric counts during the active browser session —
never images, frames, crops, or personal identifiers.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

import streamlit as st

from src.utils.pipeline import empty_class_counts


def init_session_analytics() -> None:
    """Ensure anonymous session counters exist in st.session_state."""
    if "session_runs" not in st.session_state:
        st.session_state["session_runs"] = []  # list of dicts with counts & timestamp
    if "session_totals" not in st.session_state:
        st.session_state["session_totals"] = empty_class_counts()


def record_anonymous_run(
    input_mode: str,
    model_name: str,
    counts: Dict[str, int],
) -> None:
    """Append an anonymous scan tally to the current browser session."""
    init_session_analytics()
    total_faces = sum(counts.values())
    if total_faces == 0:
        return

    for k, v in counts.items():
        st.session_state["session_totals"][k] = (
            st.session_state["session_totals"].get(k, 0) + int(v)
        )

    st.session_state["session_runs"].append(
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "input_mode": input_mode,
            "model": model_name,
            "with_mask": counts.get("with_mask", 0),
            "without_mask": counts.get("without_mask", 0),
            "mask_weared_incorrect": counts.get("mask_weared_incorrect", 0),
            "uncertain": counts.get("uncertain", 0),
            "total_faces": total_faces,
        }
    )


def get_session_totals() -> Dict[str, int]:
    init_session_analytics()
    return dict(st.session_state["session_totals"])


def get_session_runs() -> List[Dict[str, Any]]:
    init_session_analytics()
    return list(st.session_state["session_runs"])


def clear_session_analytics() -> None:
    st.session_state["session_runs"] = []
    st.session_state["session_totals"] = empty_class_counts()
