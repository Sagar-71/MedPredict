import pytest
from fastapi.testclient import TestClient

from src.api_server import app

VALID_PAYLOAD = {
    "age": 57, "sex": 1, "cp": 4, "trestbps": 140, "chol": 241,
    "fbs": 0, "restecg": 0, "thalach": 123, "exang": 1,
    "oldpeak": 0.2, "slope": 2,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_version"]


def test_predict_valid_request(client):
    r = client.post("/predict", json=VALID_PAYLOAD)
    assert r.status_code == 200
    body = r.json()
    assert 0.0 <= body["probability"] <= 1.0
    assert body["model_version"]


def test_predict_out_of_range_value_rejected(client):
    bad_payload = dict(VALID_PAYLOAD, age=250)  # above config.FEATURE_BOUNDS["age"]
    r = client.post("/predict", json=bad_payload)
    assert r.status_code == 422


def test_predict_invalid_categorical_code_rejected(client):
    bad_payload = dict(VALID_PAYLOAD, cp=9)  # not in {1,2,3,4}
    r = client.post("/predict", json=bad_payload)
    assert r.status_code == 422


def test_predict_missing_field_rejected(client):
    incomplete_payload = dict(VALID_PAYLOAD)
    del incomplete_payload["cp"]
    r = client.post("/predict", json=incomplete_payload)
    assert r.status_code == 422
