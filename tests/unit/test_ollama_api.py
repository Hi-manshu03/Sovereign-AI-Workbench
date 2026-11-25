"""Tests for local Ollama API routes."""

from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.core.exceptions import ServiceUnavailableError
from backend.app.main import create_app
from backend.app.schemas.ollama import ChatResponse, HealthResponse


def test_chat_route(monkeypatch) -> None:
    async def generate_chat(config, prompt, model):
        return ChatResponse(
            response="verified locally",
            model=config.ollama_model_name,
            latency_ms=12,
        )

    monkeypatch.setattr(
        "backend.app.api.ollama.generate_chat",
        generate_chat,
    )
    response = TestClient(create_app(Settings())).post(
        "/chat",
        json={"prompt": "Verify local inference"},
    )

    assert response.status_code == 200
    assert response.json()["response"] == "verified locally"
    assert response.json()["model"] == "qwen3:8b"


def test_chat_rejects_blank_prompt() -> None:
    response = TestClient(create_app(Settings())).post(
        "/chat",
        json={"prompt": "   "},
    )

    assert response.status_code == 422


def test_chat_returns_safe_503(monkeypatch) -> None:
    async def generate_chat(config, prompt, model):
        raise ServiceUnavailableError("The local Ollama service is unavailable.")

    monkeypatch.setattr(
        "backend.app.api.ollama.generate_chat",
        generate_chat,
    )
    response = TestClient(create_app(Settings())).post(
        "/chat",
        json={"prompt": "Hello"},
    )

    assert response.status_code == 503
    assert "unavailable" in response.json()["detail"]


def test_health_route(monkeypatch) -> None:
    async def check_ollama(config):
        return HealthResponse(
            status="ok",
            ollama_status="available",
            model=config.ollama_model_name,
        )

    monkeypatch.setattr(
        "backend.app.api.ollama.check_ollama",
        check_ollama,
    )
    response = TestClient(create_app(Settings())).get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "ollama_status": "available",
        "model": "qwen3:8b",
    }
