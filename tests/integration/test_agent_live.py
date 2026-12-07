"""Conditional live integration tests for the central agent."""

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app


@pytest.fixture
def live_services_available():
    config = Settings()
    try:
        with httpx.Client(timeout=5.0) as client:
            client.get(f"{config.ollama_base_url}/api/tags").raise_for_status()
    except (httpx.RequestError, httpx.HTTPStatusError):
        pytest.skip("Ollama is not available")
    return config


def test_live_agent_general_workflow(live_services_available) -> None:
    config = live_services_available
    response = TestClient(create_app(config)).post(
        "/agent/run",
        json={"request": "Explain preventive maintenance briefly", "tools": []},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["original_request"] == "Explain preventive maintenance briefly"
    assert result["predicted_task_category"]
    assert result["selected_model"] in {"qwen3:8b", "llama3.1:8b"}
    assert result["final_answer"]


def test_live_agent_mcp_allowlist(live_services_available) -> None:
    config = live_services_available
    response = TestClient(create_app(config)).post(
        "/agent/run",
        json={
            "request": "Return project information",
            "tools": [{"tool_name": "get_project_info", "arguments": {}}],
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert len(result["tools_executed"]) == 1
    assert result["tools_executed"][0]["tool_name"] == "get_project_info"
