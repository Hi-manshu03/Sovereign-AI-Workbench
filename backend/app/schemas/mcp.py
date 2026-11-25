from pydantic import BaseModel, Field


class ToolCallRequest(BaseModel):
    arguments: dict[str, object] = Field(default_factory=dict)


class MCPTool(BaseModel):
    name: str
    description: str | None = None


class MCPToolListResponse(BaseModel):
    tools: list[MCPTool]


class MCPToolCallResponse(BaseModel):
    tool: str
    result: object
