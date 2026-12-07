"""Live STDIO MCP integration test."""

from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app


def test_live_mcp_discovery_and_call(tmp_path) -> None:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        local_data_dir=tmp_path,
        backend_api_url="http://127.0.0.1:1",
        ollama_model_name="integration-model",
    )
    client = TestClient(create_app(config))

    tools_response = client.get("/mcp/tools")
    assert tools_response.status_code == 200
    discovered_tools = tools_response.json()["tools"]
    names = {tool["name"] for tool in discovered_tools}
    assert names == {
        "add_numbers",
        "classify_task",
        "get_project_info",
        "get_system_status",
        "list_indexed_documents",
        "search_knowledge_base",
    }
    assert all(tool["description"] for tool in discovered_tools)
    search_schema = next(
        tool["input_schema"]
        for tool in discovered_tools
        if tool["name"] == "search_knowledge_base"
    )
    assert search_schema["properties"]["query"]["type"] == "string"
    assert search_schema["properties"]["limit"]["type"] == "integer"
    assert "query" in search_schema["required"]
    classification_schema = next(
        tool["input_schema"]
        for tool in discovered_tools
        if tool["name"] == "classify_task"
    )
    assert classification_schema["properties"]["request"]["type"] == "string"
    assert "request" in classification_schema["required"]
    add_schema = next(
        tool["input_schema"]
        for tool in discovered_tools
        if tool["name"] == "add_numbers"
    )
    assert set(add_schema["properties"]) == {"a", "b"}
    developer_tool = next(
        tool for tool in discovered_tools if tool["name"] == "add_numbers"
    )
    assert "developer test" in developer_tool["description"].lower()

    call_response = client.post(
        "/mcp/tools/add_numbers/call",
        json={"arguments": {"a": 2, "b": 3}},
    )
    assert call_response.status_code == 200
    assert call_response.json()["tool"] == "add_numbers"
    assert call_response.json()["result"]["result"] == 5

    project_response = client.post(
        "/mcp/tools/get_project_info/call",
        json={"arguments": {}},
    )
    assert project_response.status_code == 200
    assert "Sovereign AI Workbench" in project_response.json()["result"]["result"]

    status_response = client.post(
        "/mcp/tools/get_system_status/call",
        json={"arguments": {}},
    )
    assert status_response.status_code == 200
    status = status_response.json()["result"]
    assert status["fastapi_available"] is False
    assert status["ollama_available"] is None
    assert status["model"] == "integration-model"

    unavailable_response = client.post(
        "/mcp/tools/list_indexed_documents/call",
        json={"arguments": {}},
    )
    assert unavailable_response.status_code == 503

    invalid_arguments_response = client.post(
        "/mcp/tools/search_knowledge_base/call",
        json={"arguments": {"query": " "}},
    )
    assert invalid_arguments_response.status_code == 503

    denied_response = client.post(
        "/mcp/tools/shell_execute/call",
        json={"arguments": {}},
    )
    assert denied_response.status_code == 403

    audit_response = client.get("/mcp/audit")
    assert audit_response.status_code == 200
    events = audit_response.json()
    assert any(
        event["operation"] == "mcp.call_tool"
        and event["tool_name"] == "add_numbers"
        and event["status"] == "success"
        for event in events
    )
    assert any(
        event["tool_name"] == "list_indexed_documents"
        and event["status"] == "tool_error"
        for event in events
    )
    assert any(
        event["tool_name"] == "shell_execute"
        and event["permitted"] == 0
        and event["status"] == "denied"
        for event in events
    )
