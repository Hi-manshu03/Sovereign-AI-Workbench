"""Live local Ollama integration test."""

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app


def test_live_ollama_chat() -> None:
    config = Settings()
    try:
        with httpx.Client(timeout=5.0) as client:
            client.get(f"{config.ollama_base_url}/api/tags").raise_for_status()
    except (httpx.RequestError, httpx.HTTPStatusError):
        pytest.skip("Ollama is not available")

    response = TestClient(create_app(config)).post(
        "/chat",
        json={
            "prompt": "Reply with exactly: local inference verified",
            "model": config.ollama_model_name,
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["model"] == config.ollama_model_name
    assert "local inference verified" in result["response"].lower()
    assert result["latency_ms"] >= 0
