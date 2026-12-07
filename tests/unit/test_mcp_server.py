"""Tests for MCP tools that delegate to existing Workbench APIs."""

import asyncio

import httpx
import pytest

from mcp_server import first_server


def _run(awaitable):
    return asyncio.run(awaitable)


def test_project_info_and_developer_test_tool() -> None:
    assert first_server.get_project_info() == (
        "Project: SIH 26117 Sovereign AI Workbench\n"
        "Model Runtime: Ollama\n"
        "Protocol: Model Context Protocol\n"
        "Transport: STDIO\n"
        "Processing: Local"
    )
    assert first_server.add_numbers(7, 8) == 15


def test_system_status_reports_verified_backend_health(monkeypatch) -> None:
    async def backend_response(method, path, *, payload=None):
        assert (method, path, payload) == ("GET", "/health", None)
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "ollama_status": "available",
                "model": "qwen3:8b",
            },
            request=httpx.Request("GET", "http://127.0.0.1:8000/health"),
        )

    monkeypatch.setattr(first_server, "_backend_response", backend_response)

    result = _run(first_server.get_system_status())

    assert result == {
        "fastapi_available": True,
        "ollama_available": True,
        "model": "qwen3:8b",
    }


def test_system_status_distinguishes_backend_and_ollama_availability(
    monkeypatch,
) -> None:
    async def ollama_unavailable(method, path, *, payload=None):
        return httpx.Response(
            503,
            json={"detail": "Configured Ollama models are unavailable."},
            request=httpx.Request("GET", "http://127.0.0.1:8000/health"),
        )

    monkeypatch.setattr(first_server, "_backend_response", ollama_unavailable)
    result = _run(first_server.get_system_status())
    assert result["fastapi_available"] is True
    assert result["ollama_available"] is False
    assert "Ollama models" in result["detail"]

    async def backend_unavailable(method, path, *, payload=None):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(first_server, "_backend_response", backend_unavailable)
    result = _run(first_server.get_system_status())
    assert result["fastapi_available"] is False
    assert result["ollama_available"] is None


def test_list_indexed_documents_uses_existing_documents_api(monkeypatch) -> None:
    calls = []
    documents = [
        {
            "document_id": "doc-1",
            "filename": "inspection.txt",
            "processing_status": "complete",
            "chunk_count": 2,
        }
    ]

    async def backend_json(method, path, *, payload=None):
        calls.append((method, path, payload))
        return documents

    monkeypatch.setattr(first_server, "_backend_json", backend_json)

    result = _run(first_server.list_indexed_documents())

    assert result == {"count": 1, "documents": documents}
    assert calls == [("GET", "/documents", None)]


def test_search_knowledge_base_preserves_api_results_and_scores(monkeypatch) -> None:
    calls = []
    response = {
        "results": [
            {
                "document_id": "doc-1",
                "filename": "inspection.txt",
                "chunk_index": 0,
                "chunk": "Pump vibration is elevated.",
                "score": 0.81,
            }
        ],
        "retrieval_latency_ms": 3,
    }

    async def backend_json(method, path, *, payload=None):
        calls.append((method, path, payload))
        return response

    monkeypatch.setattr(first_server, "_backend_json", backend_json)

    result = _run(first_server.search_knowledge_base("  pump vibration  ", 2))

    assert result == response
    assert calls == [
        ("POST", "/rag/search", {"query": "pump vibration", "limit": 2})
    ]


def test_classify_task_uses_existing_classifier_api(monkeypatch) -> None:
    calls = []

    async def backend_json(method, path, *, payload=None):
        calls.append((method, path, payload))
        return {"label": "knowledge_retrieval", "model": "llama3.1:8b"}

    monkeypatch.setattr(first_server, "_backend_json", backend_json)

    result = _run(first_server.classify_task("  Find the pump inspection  "))

    assert result == {"label": "knowledge_retrieval", "model": "llama3.1:8b"}
    assert calls == [
        ("POST", "/ml/classify", {"text": "Find the pump inspection"})
    ]


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        (first_server.search_knowledge_base, {"query": "  "}),
        (first_server.search_knowledge_base, {"query": "pump", "limit": 11}),
        (first_server.classify_task, {"request": ""}),
    ],
)
def test_tools_reject_invalid_arguments(tool, arguments) -> None:
    with pytest.raises(ValueError):
        _run(tool(**arguments))


def test_tools_report_backend_failure(monkeypatch) -> None:
    async def backend_unavailable(*args, **kwargs):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(first_server, "_backend_json", backend_unavailable)

    with pytest.raises(httpx.ConnectError):
        _run(first_server.list_indexed_documents())


def test_tools_reject_malformed_backend_responses(monkeypatch) -> None:
    async def malformed_documents(method, path, *, payload=None):
        return {"documents": "not-a-list"}

    monkeypatch.setattr(first_server, "_backend_json", malformed_documents)
    with pytest.raises(TypeError, match="invalid document list"):
        _run(first_server.list_indexed_documents())

    async def malformed_search(method, path, *, payload=None):
        return {"results": None}

    monkeypatch.setattr(first_server, "_backend_json", malformed_search)
    with pytest.raises(TypeError, match="invalid search response"):
        _run(first_server.search_knowledge_base("pump"))

    async def malformed_classification(method, path, *, payload=None):
        return {"label": "knowledge_retrieval"}

    monkeypatch.setattr(first_server, "_backend_json", malformed_classification)
    with pytest.raises(TypeError, match="invalid response"):
        _run(first_server.classify_task("Find the pump inspection"))
