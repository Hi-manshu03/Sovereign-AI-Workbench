"""Tests for document extraction, RAG, and exports."""

import hashlib
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import pymupdf
import pytest
from docx import Document
from fastapi.testclient import TestClient
from openpyxl import Workbook

from backend.app.core.config import Settings
from backend.app.core.exceptions import InvalidRequestError
from backend.app.database.audit import list_audit_events, record_audit_event
from backend.app.main import create_app
from backend.app.services.documents import export_document
from backend.app.services.rag import LocalRAGStore, chunk_text, extract_text


def test_txt_ingestion_and_search(tmp_path) -> None:
    database_path = tmp_path / "workbench.db"
    config = Settings(
        database_url=f"sqlite:///{database_path}",
        local_data_dir=tmp_path,
    )
    store = LocalRAGStore(config)
    content = b"Machine vibration exceeded the approved limit."

    ingestion = store.ingest(config, "maintenance.txt", content)

    assert ingestion.chunk_count == 1
    assert ingestion.text_length == len(content)
    assert not ingestion.already_indexed
    results = store.search("machine vibration", 3).results
    assert results
    assert results[0].document_id == ingestion.document_id
    assert results[0].filename == "maintenance.txt"
    assert results[0].chunk_index == 0

    with sqlite3.connect(database_path) as connection:
        metadata = connection.execute(
            "SELECT file_hash, file_size, processing_status FROM documents"
        ).fetchone()
        stored_chunks = connection.execute(
            "SELECT chunk_text FROM document_chunks WHERE document_id = ?",
            (ingestion.document_id,),
        ).fetchall()
    assert metadata == (hashlib.sha256(content).hexdigest(), len(content), "complete")
    assert len(stored_chunks) == 1


def test_duplicate_ingestion_reuses_record_and_chunks(tmp_path) -> None:
    database_path = tmp_path / "workbench.db"
    config = Settings(
        database_url=f"sqlite:///{database_path}",
        local_data_dir=tmp_path,
    )
    store = LocalRAGStore(config)
    content = b"Pump vibration exceeded the maintenance limit."

    original = store.ingest(config, "maintenance_test.txt", content)
    duplicate = store.ingest(config, "maintenance_test.txt", content)

    assert duplicate.already_indexed
    assert duplicate.document_id == original.document_id
    assert duplicate.filename == original.filename
    assert duplicate.chunk_count == original.chunk_count
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
        assert (
            connection.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0]
            == original.chunk_count
        )


def test_same_filename_with_different_content_is_ingested(tmp_path) -> None:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'workbench.db'}",
        local_data_dir=tmp_path,
    )
    store = LocalRAGStore(config)

    first = store.ingest(config, "maintenance.txt", b"Pump vibration is elevated.")
    second = store.ingest(config, "maintenance.txt", b"Pump pressure is elevated.")

    assert not second.already_indexed
    assert second.document_id != first.document_id
    assert len(store.list_documents()) == 2


def test_different_filename_with_same_content_is_duplicate(tmp_path) -> None:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'workbench.db'}",
        local_data_dir=tmp_path,
    )
    store = LocalRAGStore(config)
    content = b"Inspection reports show elevated pump vibration."
    original = store.ingest(config, "first-name.txt", content)

    duplicate = store.ingest(config, "different-name.txt", content)

    assert duplicate.already_indexed
    assert duplicate.document_id == original.document_id
    assert duplicate.filename == "first-name.txt"
    assert len(store.list_documents()) == 1


def test_concurrent_duplicate_ingestion_creates_one_record(tmp_path) -> None:
    database_path = tmp_path / "workbench.db"
    config = Settings(
        database_url=f"sqlite:///{database_path}",
        local_data_dir=tmp_path,
    )
    stores = [LocalRAGStore(config), LocalRAGStore(config)]
    content = b"Concurrent upload of an identical inspection document."
    start = threading.Barrier(2)

    def ingest(store: LocalRAGStore):
        start.wait()
        return store.ingest(config, "inspection.txt", content)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(ingest, stores))

    assert len({result.document_id for result in results}) == 1
    assert sorted(result.already_indexed for result in results) == [False, True]
    with sqlite3.connect(database_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM document_chunks").fetchone()[0] == 1


def test_chunk_creation_respects_sentences() -> None:
    chunks = chunk_text("First sentence. Second sentence. Third sentence.", size=20)

    assert chunks == ["First sentence.", "Second sentence.", "Third sentence."]


def test_utf8_bom_is_removed() -> None:
    text = extract_text("maintenance.txt", b"\xef\xbb\xbfPressure report")
    assert text == "Pressure report"


def test_pdf_and_docx_extraction(tmp_path) -> None:
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Pressure test report")
    pdf_bytes = pdf.tobytes()
    pdf.close()
    assert "Pressure test report" in extract_text("report.pdf", pdf_bytes)

    document = Document()
    document.add_paragraph("Inspection defect found")
    stream = BytesIO()
    document.save(stream)
    assert "Inspection defect" in extract_text("report.docx", stream.getvalue())


def test_xlsx_extraction() -> None:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(["Machine", "Finding"])
    worksheet.append(["Pump A", "Vibration high"])
    stream = BytesIO()
    workbook.save(stream)

    text = extract_text("inspection.xlsx", stream.getvalue())

    assert "Pump A" in text
    assert "Vibration high" in text


@pytest.mark.parametrize("filename", ["corrupt.docx", "corrupt.xlsx"])
def test_corrupt_office_documents_are_rejected(filename: str) -> None:
    with pytest.raises(InvalidRequestError, match="could not be parsed"):
        extract_text(filename, b"not a valid office archive")


def test_rag_empty_and_no_match(tmp_path) -> None:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'workbench.db'}",
        local_data_dir=tmp_path,
    )
    store = LocalRAGStore(config)
    assert store.search("anything", 3).results == []

    store.ingest(config, "pump.txt", b"Pump vibration is elevated.")
    assert store.search("aircraft launch schedule", 3).results == []


def test_retrieval_ranks_best_matching_document_first(tmp_path) -> None:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'workbench.db'}",
        local_data_dir=tmp_path,
    )
    store = LocalRAGStore(config)
    store.ingest(
        config,
        "bearing.txt",
        b"Bearing vibration was observed and temperature reached 90 degrees.",
    )
    store.ingest(config, "pump.txt", b"Pump vibration exceeded the safe limit.")

    results = store.search("pump vibration safe limit", 2).results

    assert len(results) == 2
    assert results[0].filename == "pump.txt"
    assert results[0].score > results[1].score


def test_index_is_cached_until_ingestion(tmp_path, monkeypatch) -> None:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'workbench.db'}",
        local_data_dir=tmp_path,
    )
    store = LocalRAGStore(config)
    rebuild = store._rebuild_index
    calls = 0

    def count_rebuilds() -> None:
        nonlocal calls
        calls += 1
        rebuild()

    monkeypatch.setattr(store, "_rebuild_index", count_rebuilds)
    store.search("pump", 3)
    store.search("pump", 3)
    assert calls == 0

    store.ingest(config, "pump.txt", b"Pump vibration.")
    store.search("pump", 3)
    assert calls == 1


def test_rag_initialization_preserves_existing_audit_events(tmp_path) -> None:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'workbench.db'}",
        local_data_dir=tmp_path,
    )
    record_audit_event(
        config.database_url,
        operation="test.before_rag",
        tool_name=None,
        permitted=True,
        status="success",
    )

    LocalRAGStore(config)

    assert list_audit_events(config.database_url)[0]["operation"] == "test.before_rag"


def test_size_and_empty_text_validation(tmp_path) -> None:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'workbench.db'}",
        local_data_dir=tmp_path,
        max_upload_size_bytes=5,
    )
    store = LocalRAGStore(config)
    with pytest.raises(InvalidRequestError, match="upload size"):
        store.ingest(config, "large.txt", b"more than five bytes")

    with pytest.raises(InvalidRequestError, match="no extractable text"):
        store.ingest(config, "empty.txt", b"   ")


def test_document_exports(tmp_path) -> None:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'audit.db'}",
        local_data_dir=tmp_path,
    )

    for extension in ("docx", "xlsx", "pdf", "pptx"):
        path = export_document(
            config,
            extension,
            "Industrial Report",
            "Pressure inspection passed.",
        )
        assert path.exists()
        assert path.suffix == f".{extension}"


def test_upload_route_rejects_bad_extension(tmp_path) -> None:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'audit.db'}",
        local_data_dir=tmp_path,
    )
    response = TestClient(create_app(config)).post(
        "/documents/upload",
        files={"file": ("malware.exe", b"invalid")},
    )

    assert response.status_code == 400
    assert TestClient(create_app(config)).get("/documents").json() == []


def test_failed_parse_does_not_create_document_record(tmp_path) -> None:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'audit.db'}",
        local_data_dir=tmp_path,
    )
    client = TestClient(create_app(config))
    response = client.post(
        "/documents/upload",
        files={"file": ("corrupt.docx", b"not a valid office archive")},
    )

    assert response.status_code == 400
    assert client.get("/documents").json() == []
    assert list((tmp_path / "uploads").iterdir()) == []


def test_upload_response_reports_duplicate_and_preserves_existing_fields(tmp_path) -> None:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'audit.db'}",
        local_data_dir=tmp_path,
    )
    client = TestClient(create_app(config))
    content = b"Pump vibration exceeded the approved maintenance limit."
    original = client.post(
        "/documents/upload",
        files={"file": ("maintenance.txt", content)},
    )
    duplicate = client.post(
        "/documents/upload",
        files={"file": ("renamed.txt", content)},
    )

    assert original.status_code == 200
    original_payload = original.json()
    assert original_payload["already_indexed"] is False
    assert {
        "document_id",
        "filename",
        "text_length",
        "chunk_count",
    }.issubset(original_payload)
    assert duplicate.status_code == 200
    duplicate_payload = duplicate.json()
    assert duplicate_payload == {
        **original_payload,
        "already_indexed": True,
    }

    documents = client.get("/documents")
    assert documents.status_code == 200
    assert len(documents.json()) == 1
    retrieval = client.post("/rag/search", json={"query": "pump vibration", "limit": 3})
    assert retrieval.status_code == 200
    assert retrieval.json()["results"][0]["document_id"] == original_payload["document_id"]
