from pydantic import BaseModel, Field


class ToolCallRequest(BaseModel):
    arguments: dict[str, object] = Field(default_factory=dict)


class MCPTool(BaseModel):
    name: str
    description: str | None = None
    input_schema: dict[str, object] = Field(default_factory=dict)


class MCPToolListResponse(BaseModel):
    tools: list[MCPTool]


class MCPToolCallResponse(BaseModel):
    tool: str
    result: object
