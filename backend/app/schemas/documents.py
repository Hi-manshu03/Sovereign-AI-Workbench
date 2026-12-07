from pydantic import BaseModel, Field


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    text_length: int
    chunk_count: int
    already_indexed: bool = False


class DocumentRecord(BaseModel):
    document_id: str
    filename: str
    file_extension: str
    file_size: int
    text_length: int
    chunk_count: int
    created_at: str
    processing_status: str


class RAGSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=3, ge=1, le=10)


class RAGResult(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    chunk: str
    score: float


class RAGSearchResponse(BaseModel):
    results: list[RAGResult]
    retrieval_latency_ms: int = 0


class DocumentExportRequest(BaseModel):
    title: str = Field(default="Sovereign AI Workbench", min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=100_000)
