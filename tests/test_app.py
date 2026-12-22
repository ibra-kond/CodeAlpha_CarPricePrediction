from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("PREDICTION_LOG_ENABLED", "false")
    return AppTest.from_file(str(APP), default_timeout=60).run()


def test_app_starts_in_english_with_three_tabs(app):
    assert not app.exception
    assert app.title[0].value == "Used vehicle price estimate"
    assert [t.label for t in app.tabs] == ["Prediction", "Batch CSV", "Model & limits"]


def test_french_toggle(app):
    app.sidebar.radio[0].set_value("Français").run()
    assert not app.exception
    assert app.title[0].value.startswith("Estimation du prix")


def test_new_vehicle_changes_the_estimate(app):
    before = app.metric[0].value
    app.number_input(key="price").set_value(12.0)
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value != before


def test_language_change_keeps_the_vehicle(app):
    app.number_input(key="kms").set_value(60)
    app.button[0].click().run()
    assert "training range" in app.warning[0].value
    app.sidebar.radio[0].set_value("Français").run()
    assert app.number_input(key="kms").value == 60
    assert "domaine d'entraînement" in app.warning[0].value
