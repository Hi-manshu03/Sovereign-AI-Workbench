"""Persistence and agent integration tests for local RAG."""

import asyncio

from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.main import create_app
from backend.app.schemas.ollama import ChatResponse
from backend.app.services.agent import run_agent
from backend.app.services.rag import LocalRAGStore


class DocumentClassifier:
    def classify(self, text: str) -> str:
        return "document_analysis"


def test_upload_survives_app_recreation_and_agent_uses_source(tmp_path) -> None:
    config = Settings(
        database_url=f"sqlite:///{tmp_path / 'workbench.db'}",
        local_data_dir=tmp_path,
    )
    with TestClient(create_app(config)) as first_client:
        upload = first_client.post(
            "/documents/upload",
            files={
                "file": (
                    "pressure-report.txt",
                    b"The approved pressure limit is 20 bar.",
                )
            },
        )
    assert upload.status_code == 200
    document_id = upload.json()["document_id"]

    with TestClient(create_app(config)) as restarted_client:
        documents = restarted_client.get("/documents")
        search = restarted_client.post(
            "/rag/search",
            json={"query": "approved pressure limit", "limit": 3},
        )

    assert documents.status_code == 200
    assert documents.json()[0]["document_id"] == document_id
    assert documents.json()[0]["filename"] == "pressure-report.txt"
    assert search.status_code == 200
    assert search.json()["results"][0]["document_id"] == document_id
    assert search.json()["results"][0]["chunk_index"] == 0

    store = LocalRAGStore(config)
    captured_prompt: dict[str, str] = {}

    async def fake_ollama(settings, prompt, model):
        captured_prompt["value"] = prompt
        return ChatResponse(
            response="The approved limit is 20 bar.",
            model=model,
            latency_ms=1,
        )

    agent_response = asyncio.run(
        run_agent(
            config,
            "What is the approved pressure limit?",
            [],
            store,
            classifier=DocumentClassifier(),
            ollama_generate=fake_ollama,
        )
    )

    assert agent_response.retrieved_sources[0].document_id == document_id
    assert agent_response.retrieved_sources[0].filename == "pressure-report.txt"
    assert "UNTRUSTED_DOCUMENT_CONTEXT_BEGIN" in captured_prompt["value"]
