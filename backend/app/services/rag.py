"""Small local text extraction and TF-IDF retrieval pipeline."""

import io
import re
import uuid
from pathlib import Path

import pymupdf
from docx import Document
from openpyxl import load_workbook
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.app.core.config import Settings
from backend.app.core.exceptions import InvalidRequestError
from backend.app.schemas.documents import RAGResult, RAGSearchResponse

SUPPORTED_EXTENSIONS = frozenset({".txt", ".pdf", ".docx", ".xlsx"})


def extract_text(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise InvalidRequestError("Unsupported document type.")

    if suffix == ".txt":
        return content.decode("utf-8-sig", errors="replace")

    if suffix == ".pdf":
        document = pymupdf.open(stream=content, filetype="pdf")
        text = "\n".join(page.get_text() for page in document)
        document.close()
        return text

    if suffix == ".docx":
        document = Document(io.BytesIO(content))
        return "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
            if paragraph.text.strip()
        )

    workbook = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    rows = []
    for worksheet in workbook.worksheets:
        for row in worksheet.iter_rows(values_only=True):
            values = [str(value) for value in row if value is not None]
            if values:
                rows.append(" ".join(values))
    workbook.close()
    return "\n".join(rows)


def chunk_text(text: str, size: int = 700) -> list[str]:
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?\n])\s+", text) if sentence.strip()]
    chunks = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > size:
            chunks.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks


class LocalRAGStore:
    def __init__(self) -> None:
        self.documents: dict[str, dict[str, object]] = {}

    def ingest(self, config: Settings, filename: str, content: bytes) -> tuple[str, int, int]:
        if len(content) > config.max_upload_size_bytes:
            raise InvalidRequestError("Document exceeds the configured upload size.")

        safe_name = Path(filename).name
        text = extract_text(safe_name, content)
        if not text.strip():
            raise InvalidRequestError("Document contains no extractable text.")

        document_id = str(uuid.uuid4())
        chunks = chunk_text(text)
        if not chunks:
            raise InvalidRequestError("Document could not be split into text chunks.")

        upload_dir = config.local_data_dir / "uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        (upload_dir / f"{document_id}{Path(safe_name).suffix.lower()}").write_bytes(content)

        self.documents[document_id] = {
            "filename": safe_name,
            "chunks": chunks,
        }
        return document_id, len(chunks), len(text)

    def search(self, query: str, limit: int) -> RAGSearchResponse:
        chunk_records = [
            (document_id, str(document["filename"]), str(chunk))
            for document_id, document in self.documents.items()
            for chunk in document["chunks"]
        ]
        if not chunk_records:
            return RAGSearchResponse(results=[])

        corpus = [record[2] for record in chunk_records]
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(corpus)
        query_vector = vectorizer.transform([query])
        scores = cosine_similarity(query_vector, matrix).flatten()
        ranked = sorted(
            range(len(chunk_records)),
            key=lambda index: scores[index],
            reverse=True,
        )[:limit]

        results = [
            RAGResult(
                document_id=chunk_records[index][0],
                filename=chunk_records[index][1],
                chunk=chunk_records[index][2],
                score=round(float(scores[index]), 6),
            )
            for index in ranked
            if scores[index] > 0
        ]
        return RAGSearchResponse(results=results)
