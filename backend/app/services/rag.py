"""Persistent local document ingestion and cached TF-IDF retrieval."""

import hashlib
import io
import os
import re
import sqlite3
import time
import uuid
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pymupdf
from docx import Document
from openpyxl import load_workbook
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from backend.app.core.config import Settings
from backend.app.core.exceptions import InvalidRequestError
from backend.app.database.audit import audit_database_path
from backend.app.schemas.documents import (
    DocumentRecord,
    RAGResult,
    RAGSearchResponse,
)

SUPPORTED_EXTENSIONS = frozenset({".txt", ".pdf", ".docx", ".xlsx"})


@dataclass(frozen=True)
class DocumentIngestionResult:
    document_id: str
    filename: str
    text_length: int
    chunk_count: int
    already_indexed: bool


def extract_text(filename: str, content: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise InvalidRequestError("Unsupported document type.")

    try:
        if suffix == ".txt":
            return content.decode("utf-8-sig", errors="replace")

        if suffix == ".pdf":
            with pymupdf.open(stream=content, filetype="pdf") as document:
                return "\n".join(page.get_text() for page in document)

        if suffix == ".docx":
            document = Document(io.BytesIO(content))
            return "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
                if paragraph.text.strip()
            )

        workbook = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        try:
            rows = []
            for worksheet in workbook.worksheets:
                for row in worksheet.iter_rows(values_only=True):
                    values = [str(value) for value in row if value is not None]
                    if values:
                        rows.append(" ".join(values))
            return "\n".join(rows)
        finally:
            workbook.close()
    except (
        ValueError,
        RuntimeError,
        pymupdf.FileDataError,
        zipfile.BadZipFile,
    ) as exc:
        raise InvalidRequestError("Document could not be parsed.") from exc


def chunk_text(text: str, size: int = 700) -> list[str]:
    if size < 1:
        raise ValueError("Chunk size must be positive.")
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?\n])\s+", text)
        if sentence.strip()
    ]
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
    def __init__(self, config: Settings) -> None:
        self.database_path = audit_database_path(config.database_url)
        self.upload_dir = config.local_data_dir / "uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._index_dirty = True
        self._records: list[tuple[str, str, int, str]] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._initialize_database()
        self._rebuild_index()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize_database(self) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_extension TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    text_length INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    processing_status TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_documents_file_hash
                ON documents(file_hash)
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS document_chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL
                        REFERENCES documents(document_id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(document_id, chunk_index)
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_document_chunks_document_id
                ON document_chunks(document_id)
                """
            )

    @staticmethod
    def safe_filename(filename: str) -> str:
        return Path(filename.replace("\\", "/")).name

    def ingest(
        self,
        config: Settings,
        filename: str,
        content: bytes,
    ) -> DocumentIngestionResult:
        if len(content) > config.max_upload_size_bytes:
            raise InvalidRequestError("Document exceeds the configured upload size.")

        safe_name = self.safe_filename(filename)
        suffix = Path(safe_name).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise InvalidRequestError("Unsupported document type.")

        file_hash = hashlib.sha256(content).hexdigest()
        with self._connection() as connection:
            existing = self._find_by_hash(connection, file_hash)
        if existing is not None:
            return existing

        text = extract_text(safe_name, content)
        if not text.strip():
            raise InvalidRequestError("Document contains no extractable text.")

        chunks = chunk_text(text)
        if not chunks:
            raise InvalidRequestError("Document could not be split into text chunks.")

        document_id = str(uuid.uuid4())
        created_at = datetime.now(UTC).isoformat()
        stored_path = self.upload_dir / f"{document_id}{suffix}"
        temporary_path = self.upload_dir / f".{document_id}.tmp"
        result = DocumentIngestionResult(
            document_id=document_id,
            filename=safe_name,
            text_length=len(text),
            chunk_count=len(chunks),
            already_indexed=False,
        )

        try:
            temporary_path.write_bytes(content)
            with self._connection() as connection:
                connection.execute("BEGIN IMMEDIATE")
                existing = self._find_by_hash(connection, file_hash)
                if existing is not None:
                    return existing

                connection.execute(
                    """
                    INSERT INTO documents (
                        document_id, filename, file_extension, file_hash,
                        file_size, text_length, chunk_count, created_at,
                        processing_status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        safe_name,
                        suffix,
                        file_hash,
                        len(content),
                        len(text),
                        len(chunks),
                        created_at,
                        "complete",
                    ),
                )
                connection.executemany(
                    """
                    INSERT INTO document_chunks (
                        document_id, chunk_index, chunk_text, created_at
                    ) VALUES (?, ?, ?, ?)
                    """,
                    [
                        (document_id, index, chunk, created_at)
                        for index, chunk in enumerate(chunks)
                    ],
                )
                os.replace(temporary_path, stored_path)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            stored_path.unlink(missing_ok=True)
            raise
        finally:
            temporary_path.unlink(missing_ok=True)

        self._index_dirty = True
        return result

    @staticmethod
    def _find_by_hash(
        connection: sqlite3.Connection,
        file_hash: str,
    ) -> DocumentIngestionResult | None:
        row = connection.execute(
            """
            SELECT document_id, filename, text_length, chunk_count
            FROM documents
            WHERE file_hash = ?
            ORDER BY created_at, document_id
            LIMIT 1
            """,
            (file_hash,),
        ).fetchone()
        if row is None:
            return None
        return DocumentIngestionResult(
            document_id=str(row[0]),
            filename=str(row[1]),
            text_length=int(row[2]),
            chunk_count=int(row[3]),
            already_indexed=True,
        )

    def _rebuild_index(self) -> None:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT c.document_id, d.filename, c.chunk_index, c.chunk_text
                FROM document_chunks AS c
                JOIN documents AS d ON d.document_id = c.document_id
                WHERE d.processing_status = 'complete'
                ORDER BY c.document_id, c.chunk_index
                """
            ).fetchall()

        self._records = [
            (str(document_id), str(filename), int(chunk_index), str(chunk_text))
            for document_id, filename, chunk_index, chunk_text in rows
        ]
        self._vectorizer = None
        self._matrix = None
        if self._records:
            vectorizer = TfidfVectorizer(stop_words="english")
            try:
                self._matrix = vectorizer.fit_transform(
                    [record[3] for record in self._records]
                )
            except ValueError as exc:
                if "empty vocabulary" not in str(exc):
                    raise
            else:
                self._vectorizer = vectorizer
        self._index_dirty = False

    def search(self, query: str, limit: int) -> RAGSearchResponse:
        started_at = time.perf_counter()
        if self._index_dirty:
            self._rebuild_index()
        if not self._records or self._vectorizer is None or self._matrix is None:
            return RAGSearchResponse(
                results=[],
                retrieval_latency_ms=int((time.perf_counter() - started_at) * 1000),
            )

        query_vector = self._vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self._matrix).flatten()
        ranked = sorted(
            range(len(self._records)),
            key=lambda index: scores[index],
            reverse=True,
        )[:max(1, min(limit, 10))]
        results = [
            RAGResult(
                document_id=self._records[index][0],
                filename=self._records[index][1],
                chunk_index=self._records[index][2],
                chunk=self._records[index][3],
                score=round(float(scores[index]), 6),
            )
            for index in ranked
            if scores[index] > 0
        ]
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        return RAGSearchResponse(
            results=results,
            retrieval_latency_ms=elapsed_ms,
        )

    def list_documents(self) -> list[DocumentRecord]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT document_id, filename, file_extension, file_size,
                       text_length, chunk_count, created_at, processing_status
                FROM documents
                ORDER BY created_at DESC
                """
            ).fetchall()
        return [
            DocumentRecord(
                document_id=row[0],
                filename=row[1],
                file_extension=row[2],
                file_size=row[3],
                text_length=row[4],
                chunk_count=row[5],
                created_at=row[6],
                processing_status=row[7],
            )
            for row in rows
        ]
