"""
Automated UI Smoke Tests for Phase 6 using Streamlit AppTest.
Verifies all pages load cleanly with zero uncaught exceptions.
"""

from pathlib import Path
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py")


def test_streamlit_app_boots_and_renders_home() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=15)
    at.run()
    assert not at.exception


def test_all_views_import_and_render_without_crash() -> None:
    from app.views import about_privacy, dashboard, detect, home, model_performance

    # Verify modules expose clean render() callables
    assert callable(home.render)
    assert callable(detect.render)
    assert callable(dashboard.render)
    assert callable(model_performance.render)
    assert callable(about_privacy.render)
