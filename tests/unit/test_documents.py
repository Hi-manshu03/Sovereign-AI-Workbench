"""Tests for document extraction, RAG, and exports."""

from io import BytesIO

import pymupdf
from docx import Document
from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.app.services.documents import export_document
from backend.app.services.rag import LocalRAGStore, extract_text


def test_txt_ingestion_and_search(tmp_path) -> None:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'audit.db'}",
        local_data_dir=tmp_path,
    )
    store = LocalRAGStore()

    document_id, chunk_count, text_length = store.ingest(
        config,
        "maintenance.txt",
        b"Machine vibration exceeded the approved limit.",
    )

    assert chunk_count == 1
    assert text_length > 0
    results = store.search("machine vibration", 3).results
    assert results
    assert results[0].document_id == document_id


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
