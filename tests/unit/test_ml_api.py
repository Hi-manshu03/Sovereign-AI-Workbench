"""Tests for supervised classification API."""

from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app


def test_blank_classification_prompt_is_rejected() -> None:
    response = TestClient(create_app(Settings())).post(
        "/ml/classify",
        json={"text": "   "},
    )

    assert response.status_code == 422


def test_metrics_endpoint_shape() -> None:
    response = TestClient(create_app(Settings())).get("/ml/metrics")

    assert response.status_code == 200
    data = response.json()
    assert data["model"] == "TF-IDF + LinearSVC"
    assert len(data["labels"]) == 4
