"""Headless Streamlit AppTest smoke test for the AirPulse dashboard."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_streamlit_dashboard_renders_without_exceptions() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit app raised exceptions: {at.exception}"
    assert len(at.title) == 1
    assert "AirPulse" in at.title[0].value
    assert len(at.metric) >= 5
