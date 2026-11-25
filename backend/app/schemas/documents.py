from pydantic import BaseModel, Field


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    text_length: int
    chunk_count: int


class RAGSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=3, ge=1, le=10)


class RAGResult(BaseModel):
    document_id: str
    filename: str
    chunk: str
    score: float


class RAGSearchResponse(BaseModel):
    results: list[RAGResult]


class DocumentExportRequest(BaseModel):
    title: str = Field(default="Sovereign AI Workbench", min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=100_000)
