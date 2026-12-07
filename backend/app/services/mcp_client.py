"""MCP STDIO client and permission boundary."""

import os
import sys
from pathlib import Path

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    PermissionDeniedError,
    ServiceUnavailableError,
)
from backend.app.database.audit import record_audit_event
from backend.app.schemas.mcp import MCPTool, MCPToolCallResponse, MCPToolListResponse

ALLOWED_MCP_TOOLS = frozenset(
    {
        "add_numbers",
        "classify_task",
        "get_project_info",
        "get_system_status",
        "list_indexed_documents",
        "search_knowledge_base",
    }
)


def _server_parameters(config: Settings) -> StdioServerParameters:
    project_root = Path(__file__).resolve().parents[3]
    environment = os.environ.copy()
    environment["BACKEND_API_URL"] = config.backend_api_url
    environment["OLLAMA_MODEL_NAME"] = config.ollama_model_name
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.first_server"],
        cwd=project_root,
        env=environment,
    )


def _record(config: Settings, operation: str, tool_name: str | None, permitted: bool, status: str) -> None:
    record_audit_event(
        config.database_url,
        operation=operation,
        tool_name=tool_name,
        permitted=permitted,
        status=status,
    )


async def list_mcp_tools(config: Settings) -> MCPToolListResponse:
    try:
        async with (
            stdio_client(_server_parameters(config)) as streams,
            ClientSession(streams[0], streams[1]) as session,
        ):
            await session.initialize()
            discovered = await session.list_tools()
    except Exception as exc:
        _record(config, "mcp.list_tools", None, True, "error")
        raise ServiceUnavailableError("The local MCP server is unavailable.") from exc

    _record(config, "mcp.list_tools", None, True, "success")
    return MCPToolListResponse(
        tools=[
            MCPTool(
                name=tool.name,
                description=tool.description,
                input_schema=tool.input_schema,
            )
            for tool in discovered.tools
            if tool.name in ALLOWED_MCP_TOOLS
        ]
    )


async def call_mcp_tool(
    config: Settings,
    tool_name: str,
    arguments: dict[str, object],
) -> MCPToolCallResponse:
    if tool_name not in ALLOWED_MCP_TOOLS:
        _record(config, "mcp.call_tool", tool_name, False, "denied")
        raise PermissionDeniedError("This MCP tool is not permitted.")

    try:
        async with (
            stdio_client(_server_parameters(config)) as streams,
            ClientSession(streams[0], streams[1]) as session,
        ):
            await session.initialize()
            call_result = await session.call_tool(tool_name, arguments)
    except Exception as exc:
        _record(config, "mcp.call_tool", tool_name, True, "error")
        raise ServiceUnavailableError("The local MCP server could not execute the tool.") from exc

    if getattr(call_result, "is_error", False):
        _record(config, "mcp.call_tool", tool_name, True, "tool_error")
        raise ServiceUnavailableError("The MCP tool returned an error.")

    _record(config, "mcp.call_tool", tool_name, True, "success")
    structured_content = getattr(call_result, "structured_content", None)
    if structured_content is not None:
        result = structured_content
    elif call_result.content:
        result = getattr(call_result.content[0], "text", call_result.content[0])
    else:
        result = None
    return MCPToolCallResponse(
        tool=tool_name,
        result=result,
    )
