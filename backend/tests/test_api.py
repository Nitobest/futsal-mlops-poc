"""End-to-end tests for the MLOps POC FastAPI app.

Drives the app through FastAPI's TestClient so we exercise the same path
the Streamlit frontend takes in production.
"""

import pytest
from fastapi.testclient import TestClient

from app.main_poc import app
from mlops.config import SYNTHETIC_FEATURE_NAMES


@pytest.fixture(scope="module")
def client(trained_champion) -> TestClient:  # noqa: ARG001 — fixture for side-effect
    # Reset cached model loader so the API picks up the SQLite-backed champion.
    from mlops import model_loader

    model_loader._CACHE["model"] = None
    model_loader._CACHE["version"] = None
    return TestClient(app)


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_root_describes_service(client: TestClient) -> None:
    body = client.get("/").json()
    assert body["service"] == "futsal-mlops-api"
    assert "metrics" in body


def test_predict_returns_prediction(client: TestClient) -> None:
    payload = {"features": {name: 0.0 for name in SYNTHETIC_FEATURE_NAMES}}
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert "is_goal_predicted" in body
    assert 0.0 <= body["is_goal_probability"] <= 1.0
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["model_version"] is not None


def test_metrics_endpoint_exposes_counters(client: TestClient) -> None:
    # Drive at least one prediction so the counter is non-zero
    client.post(
        "/api/v1/predict",
        json={"features": {name: 0.0 for name in SYNTHETIC_FEATURE_NAMES}},
    )
    metrics = client.get("/metrics").text
    assert "futsal_prediction_count_total" in metrics
    assert "futsal_prediction_latency_seconds" in metrics
