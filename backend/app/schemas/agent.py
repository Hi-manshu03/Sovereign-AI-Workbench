from pydantic import BaseModel, Field, field_validator


class AgentToolRequest(BaseModel):
    tool_name: str = Field(min_length=1, max_length=100)
    arguments: dict[str, object] = Field(default_factory=dict)


class AgentRequest(BaseModel):
    request: str = Field(min_length=1, max_length=20_000)
    tools: list[AgentToolRequest] = Field(default_factory=list, max_length=10)

    @field_validator("request")
    @classmethod
    def reject_blank_request(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Request must not be blank.")
        return value.strip()


class RetrievedSource(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    chunk: str
    score: float


class ExecutedTool(BaseModel):
    tool_name: str
    result: object


class AgentResponse(BaseModel):
    original_request: str
    predicted_task_category: str
    selected_model: str
    retrieved_sources: list[RetrievedSource]
    tools_executed: list[ExecutedTool]
    final_answer: str
    execution_duration_ms: int
    warnings: list[str]
