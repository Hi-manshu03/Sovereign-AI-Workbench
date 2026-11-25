"""Local MCP tool API routes."""

from fastapi import APIRouter, Query

from backend.app.core.config import Settings
from backend.app.database.audit import list_audit_events
from backend.app.schemas.mcp import (
    MCPToolCallResponse,
    MCPToolListResponse,
    ToolCallRequest,
)
from backend.app.services.mcp_client import call_mcp_tool, list_mcp_tools


def create_mcp_router(config: Settings) -> APIRouter:
    router = APIRouter(prefix="/mcp", tags=["local-mcp"])

    @router.get("/tools", response_model=MCPToolListResponse)
    async def tools() -> MCPToolListResponse:
        return await list_mcp_tools(config)

    @router.post("/tools/{tool_name}/call", response_model=MCPToolCallResponse)
    async def call(tool_name: str, request: ToolCallRequest) -> MCPToolCallResponse:
        return await call_mcp_tool(config, tool_name, request.arguments)

    @router.get("/audit")
    async def audit(
        limit: int = Query(default=50, ge=1, le=500),
    ) -> list[dict[str, object]]:
        return list_audit_events(config.database_url, limit)

    return router
