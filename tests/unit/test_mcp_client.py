"""Tests for MCP permission checks and audit behavior."""

import asyncio
from contextlib import asynccontextmanager

import pytest

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    PermissionDeniedError,
    ServiceUnavailableError,
)
from backend.app.database.audit import list_audit_events
from backend.app.services import mcp_client


def _config(tmp_path) -> Settings:
    return Settings(database_url=f"sqlite:///{tmp_path / 'audit.db'}")


def test_unpermitted_tool_is_denied_and_audited(tmp_path) -> None:
    config = _config(tmp_path)

    with pytest.raises(PermissionDeniedError):
        asyncio.run(mcp_client.call_mcp_tool(config, "shell_execute", {}))

    event = list_audit_events(config.database_url)[0]
    assert event["operation"] == "mcp.call_tool"
    assert event["tool_name"] == "shell_execute"
    assert event["permitted"] == 0
    assert event["status"] == "denied"


def test_unavailable_mcp_server_is_reported_and_audited(
    monkeypatch,
    tmp_path,
) -> None:
    config = _config(tmp_path)

    @asynccontextmanager
    async def unavailable_server(parameters):
        raise OSError("MCP process unavailable")
        yield parameters

    monkeypatch.setattr(mcp_client, "stdio_client", unavailable_server)

    with pytest.raises(ServiceUnavailableError, match="MCP server is unavailable"):
        asyncio.run(mcp_client.list_mcp_tools(config))

    event = list_audit_events(config.database_url)[0]
    assert event["operation"] == "mcp.list_tools"
    assert event["status"] == "error"
