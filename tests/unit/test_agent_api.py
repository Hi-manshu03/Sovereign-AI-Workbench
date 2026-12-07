"""API tests for central agent orchestration."""

from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app


def test_agent_rejects_blank_request() -> None:
    response = TestClient(create_app(Settings())).post(
        "/agent/run",
        json={"request": "   ", "tools": []},
    )

    assert response.status_code == 422


def test_agent_rejects_too_many_requested_tools() -> None:
    response = TestClient(create_app(Settings())).post(
        "/agent/run",
        json={
            "request": "Run tools",
            "tools": [
                {"tool_name": "add_numbers", "arguments": {}}
                for _ in range(11)
            ],
        },
    )

    assert response.status_code == 422
