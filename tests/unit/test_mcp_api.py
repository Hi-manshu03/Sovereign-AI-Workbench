"""Tests for the MCP API and permission boundary."""

from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.core.exceptions import PermissionDeniedError
from backend.app.main import create_app
from backend.app.schemas.mcp import MCPTool, MCPToolListResponse


def test_mcp_tools_route(monkeypatch, tmp_path) -> None:
    async def list_mcp_tools(config):
        return MCPToolListResponse(
            tools=[MCPTool(name="add_numbers", description="Add two numbers")]
        )

    monkeypatch.setattr("backend.app.api.mcp.list_mcp_tools", list_mcp_tools)
    config = Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}")
    response = TestClient(create_app(config)).get("/mcp/tools")

    assert response.status_code == 200
    assert response.json()["tools"][0]["name"] == "add_numbers"


def test_mcp_denies_unlisted_tool(monkeypatch, tmp_path) -> None:
    async def call_mcp_tool(config, tool_name, arguments):
        raise PermissionDeniedError("This MCP tool is not permitted.")

    monkeypatch.setattr("backend.app.api.mcp.call_mcp_tool", call_mcp_tool)
    config = Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}")
    response = TestClient(create_app(config)).post(
        "/mcp/tools/unlisted/call",
        json={"arguments": {}},
    )

    assert response.status_code == 403
    assert "not permitted" in response.json()["detail"]


def test_audit_route_returns_empty_initially(tmp_path) -> None:
    config = Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}")
    response = TestClient(create_app(config)).get("/mcp/audit")

    assert response.status_code == 200
    assert response.json() == []
