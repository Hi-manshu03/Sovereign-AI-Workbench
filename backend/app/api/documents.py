"""Document upload, retrieval, and export API."""

from fastapi import APIRouter, UploadFile
from fastapi.responses import FileResponse

from backend.app.core.config import Settings
from backend.app.schemas.documents import (
    DocumentExportRequest,
    DocumentUploadResponse,
    RAGSearchRequest,
    RAGSearchResponse,
)
from backend.app.services.documents import export_document
from backend.app.services.rag import LocalRAGStore


def create_document_router(config: Settings) -> APIRouter:
    router = APIRouter(tags=["documents"])
    rag_store = LocalRAGStore()

    @router.post("/documents/upload", response_model=DocumentUploadResponse)
    async def upload(file: UploadFile) -> DocumentUploadResponse:
        content = await file.read(config.max_upload_size_bytes + 1)
        document_id, chunk_count, text_length = rag_store.ingest(
            config,
            file.filename or "document",
            content,
        )
        return DocumentUploadResponse(
            document_id=document_id,
            filename=file.filename or "document",
            text_length=text_length,
            chunk_count=chunk_count,
        )

    @router.post("/rag/search", response_model=RAGSearchResponse)
    async def search(request: RAGSearchRequest) -> RAGSearchResponse:
        return rag_store.search(request.query, request.limit)

    @router.post("/documents/export/{format_name}")
    async def export(format_name: str, request: DocumentExportRequest) -> FileResponse:
        try:
            output_path = export_document(
                config,
                format_name,
                request.title,
                request.content,
            )
        except ValueError as exc:
            from backend.app.core.exceptions import InvalidRequestError

            raise InvalidRequestError(str(exc)) from exc
        return FileResponse(output_path, filename=output_path.name)

    return router
