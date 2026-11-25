"""Live STDIO MCP integration test."""

from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app


def test_live_mcp_discovery_and_call(tmp_path) -> None:
    config = Settings(database_url=f"sqlite:///{tmp_path / 'test.db'}")
    client = TestClient(create_app(config))

    tools_response = client.get("/mcp/tools")
    assert tools_response.status_code == 200
    names = {tool["name"] for tool in tools_response.json()["tools"]}
    assert {"add_numbers", "get_project_info"} <= names

    call_response = client.post(
        "/mcp/tools/add_numbers/call",
        json={"arguments": {"a": 2, "b": 3}},
    )
    assert call_response.status_code == 200
    assert call_response.json()["tool"] == "add_numbers"

    audit_response = client.get("/mcp/audit")
    assert audit_response.status_code == 200
    assert any(event["operation"] == "mcp.call_tool" for event in audit_response.json())
