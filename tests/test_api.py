import json

import pytest
from fastapi.testclient import TestClient

from car_price.api import app

BODY = {
    "car_name": "swift",
    "year": 2014,
    "present_price": 6.87,
    "driven_kms": 42450,
    "fuel_type": "Diesel",
    "selling_type": "Dealer",
    "transmission": "Manual",
    "owner": 0,
}


@pytest.fixture
def log_file(tmp_path, monkeypatch):
    path = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(path))
    monkeypatch.setenv("PREDICTION_LOG_ENABLED", "true")
    monkeypatch.delenv("API_KEY", raising=False)
    return path


@pytest.fixture
def client(log_file):
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_model_info(client):
    body = client.get("/model-info").json()
    assert body["test_metrics"]["mae"] > 0
    assert set(body["validity_domain"]["numeric"]) == {"car", "two_wheeler"}


def test_predict_and_log_without_name(client, log_file):
    response = client.post("/predict", json=BODY)
    assert response.status_code == 200
    body = response.json()
    assert body["lower"] < body["estimate"] < body["upper"]
    assert body["unit"] == "lakh INR"
    entry = json.loads(log_file.read_text())
    assert "swift" not in json.dumps(entry)


def test_log_can_be_disabled(client, log_file, monkeypatch):
    monkeypatch.setenv("PREDICTION_LOG_ENABLED", "false")
    assert client.post("/predict", json=BODY).status_code == 200
    assert not log_file.exists()


@pytest.mark.parametrize(
    "change",
    [
        {"present_price": -1},
        {"fuel_type": "Steam"},
        {"year": "old"},
        {"colour": "red"},
        {"car_name": "zebra"},
    ],
)
def test_invalid_input_is_422(client, change):
    response = client.post("/predict", json=BODY | change)
    assert response.status_code == 422
    assert response.json()["detail"]


def test_out_of_domain_is_accepted_with_warning(client):
    response = client.post("/predict", json=BODY | {"driven_kms": 1_500_000})
    assert response.status_code == 200
    assert "extrapolation" in response.json()["warnings"][0]


def test_api_key_when_configured(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "test-only-key")
    assert client.post("/predict", json=BODY).status_code == 401
    ok = client.post("/predict", json=BODY, headers={"X-API-Key": "test-only-key"})
    assert ok.status_code == 200
    assert client.get("/health").status_code == 200


def test_missing_model_is_503(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    with TestClient(app) as test_client:
        assert test_client.get("/health").status_code == 503
        assert test_client.post("/predict", json=BODY).status_code == 503
