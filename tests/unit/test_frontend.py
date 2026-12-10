"""Tests for Streamlit form validation."""

from pathlib import Path
from typing import ClassVar

import httpx
import streamlit as st
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_APP = PROJECT_ROOT / "frontend" / "app.py"


class _FakeResponse:
    def __init__(self, payload) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self):
        return self.payload


class _FakeClient:
    tools: ClassVar[list[dict[str, object]]] = [
        {
            "name": "get_project_info",
            "description": "Workbench information",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "get_system_status",
            "description": "Checked local service status",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "list_indexed_documents",
            "description": "List indexed documents",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
        {
            "name": "search_knowledge_base",
            "description": "Search indexed passages",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer", "default": 3},
                },
                "required": ["query"],
            },
        },
        {
            "name": "classify_task",
            "description": "Classify a request",
            "input_schema": {
                "type": "object",
                "properties": {"request": {"type": "string"}},
                "required": ["request"],
            },
        },
        {
            "name": "add_numbers",
            "description": "Developer test",
            "input_schema": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
        },
    ]

    def __init__(self, *args, **kwargs) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args) -> None:
        return None

    def request(self, method, url, **kwargs):
        if url.endswith("/health"):
            return _FakeResponse(
                {
                    "status": "ok",
                    "ollama_status": "available",
                    "model": "qwen3:8b",
                }
            )
        if url.endswith("/mcp/tools"):
            return _FakeResponse({"tools": self.tools})
        if url.endswith("/documents"):
            return _FakeResponse([])
        if url.endswith("/mcp/audit"):
            return _FakeResponse([])
        raise AssertionError(f"Unexpected frontend request: {method} {url}")


class _InferenceFakeClient(_FakeClient):
    requests: ClassVar[list[tuple[str, float]]] = []
    timeout_chat = False

    def __init__(self, *args, **kwargs) -> None:
        self.timeout = kwargs["timeout"]

    def request(self, method, url, **kwargs):
        if url.endswith("/chat"):
            self.requests.append(("/chat", self.timeout))
            if self.timeout_chat:
                raise httpx.ReadTimeout("client timeout")
            return _FakeResponse(
                {
                    "response": "Short chat response",
                    "model": "qwen3:8b",
                    "latency_ms": 1,
                }
            )
        if url.endswith("/agent/run"):
            self.requests.append(("/agent/run", self.timeout))
            return _FakeResponse(
                {
                    "predicted_task_category": "general_qa",
                    "selected_model": "qwen3:8b",
                    "execution_duration_ms": 1,
                    "retrieved_sources": [],
                    "tools_executed": [],
                    "warnings": [],
                    "final_answer": "Short agent response",
                }
            )
        return super().request(method, url, **kwargs)


class _GroundedChartFakeClient(_FakeClient):
    explanation = (
        "P-101 normal operating pressure is 18 bar; "
        "approved pressure is 20 bar."
    )

    def request(self, method, url, **kwargs):
        if url.endswith("/rag/search"):
            return _FakeResponse(
                {
                    "results": [
                        {
                            "filename": "01_Utility_Operations_Reference.txt",
                            "document_id": "reference-id",
                            "chunk_index": 1,
                            "score": 0.9,
                            "chunk": (
                                "UTILITY WATER PUMP P-101 - QUICK REFERENCE\n"
                                "Normal operating pressure: 18 bar\n"
                                "Approved operating pressure for this fictional "
                                "test scenario: 20 bar\n"
                                "AIR COMPRESSOR AC-202 - QUICK REFERENCE\n"
                                "Normal operating pressure: 7.5 bar"
                            ),
                        }
                    ],
                    "retrieval_latency_ms": 1,
                }
            )
        if url.endswith("/chat"):
            return _FakeResponse(
                {
                    "response": self.explanation,
                    "model": "qwen3:8b",
                    "latency_ms": 1,
                }
            )
        return super().request(method, url, **kwargs)


def test_form_submits_allow_empty_input_and_show_validation(monkeypatch) -> None:
    monkeypatch.setenv("SIH_API_URL", "http://127.0.0.1:1")
    app = AppTest.from_file(str(FRONTEND_APP), default_timeout=15).run()
    assert not app.exception

    cases = (
        ("AI Workspace", "run_agent", "Enter an agent request before running."),
        ("AI Workspace", "send_chat", "Enter a prompt before sending."),
        ("Knowledge Base", "ingest_document", "Choose a supported file before ingestion."),
        ("Knowledge Retrieval", "search_documents", "Enter a search query before searching."),
        ("ML & Routing", "classify_task", "Enter text to classify."),
        (
            "Export Center",
            "generate_document",
            "Enter document content before generating an export.",
        ),
    )
    for section, button_key, expected_warning in cases:
        app.radio(key="sidebar_section").set_value(section).run()
        assert not app.exception
        submit = app.button(key=button_key)
        assert not submit.disabled

        submit.click().run()

        assert not app.exception
        assert any(warning.value == expected_warning for warning in app.warning)

    app.session_state["classification_result"] = {
        "label": "knowledge_retrieval",
        "model": "llama3.1:8b",
    }
    app.radio(key="sidebar_section").set_value("ML & Routing").run()
    assert not app.exception
    assert any("Task: knowledge_retrieval" in item.value for item in app.markdown)

    app.radio(key="sidebar_section").set_value("Dashboard").run()
    app.radio(key="sidebar_section").set_value("ML & Routing").run()
    assert not app.exception
    assert any("Task: knowledge_retrieval" in item.value for item in app.markdown)

    app.session_state["document_upload_result"] = {
        "document_id": "test-document",
        "filename": "test.txt",
    }
    app.radio(key="sidebar_section").set_value("Knowledge Base").run()
    assert not app.exception
    assert any(item.value == "Document upload completed." for item in app.success)

    app.radio(key="sidebar_section").set_value("Dashboard").run()
    app.radio(key="sidebar_section").set_value("Knowledge Base").run()
    assert not app.exception
    assert any(item.value == "Document upload completed." for item in app.success)


def test_grounded_chart_uses_retrieved_values_and_supports_both_chart_types(
    monkeypatch,
) -> None:
    monkeypatch.setenv("SIH_API_URL", "http://mock-workbench")
    monkeypatch.setattr(httpx, "Client", _GroundedChartFakeClient)
    st.cache_data.clear()

    app = AppTest.from_file(str(FRONTEND_APP), default_timeout=15).run()
    app.radio(key="sidebar_section").set_value("Knowledge Retrieval").run()

    app.button(key="create_grounded_chart").click().run()
    assert not app.exception
    result = app.session_state["grounded_chart_result"]
    assert [point["value"] for point in result["points"]] == [18, 20]
    assert len(app.get("vega_lite_chart")) == 1
    assert any("18 bar" in item.value and "20 bar" in item.value for item in app.markdown)
    assert any("01_Utility_Operations_Reference.txt" in str(item.value) for item in app.dataframe)

    app.selectbox(key="grounded_chart_type").select("Line chart")
    app.button(key="create_grounded_chart").click().run()
    assert not app.exception
    assert app.session_state["grounded_chart_result"]["chart_type"] == "Line chart"
    assert len(app.get("vega_lite_chart")) == 1


def test_grounded_chart_hides_explanation_with_unretrieved_numbers(monkeypatch) -> None:
    monkeypatch.setenv("SIH_API_URL", "http://mock-workbench")
    monkeypatch.setattr(httpx, "Client", _GroundedChartFakeClient)
    monkeypatch.setattr(
        _GroundedChartFakeClient,
        "explanation",
        "The difference is 2 bar.",
    )
    st.cache_data.clear()

    app = AppTest.from_file(str(FRONTEND_APP), default_timeout=15).run()
    app.radio(key="sidebar_section").set_value("Knowledge Retrieval").run()
    app.button(key="create_grounded_chart").click().run()

    assert not app.exception
    assert len(app.get("vega_lite_chart")) == 1
    assert any(
        "not present in the retrieved measurements" in item.value
        for item in app.warning
    )
    assert not any("The difference is 2 bar" in item.value for item in app.markdown)


def test_chat_and_agent_use_shared_configured_timeout(monkeypatch) -> None:
    monkeypatch.setenv("SIH_API_URL", "http://mock-workbench")
    monkeypatch.setenv("INFERENCE_TIMEOUT_SECONDS", "300")
    monkeypatch.setenv("API_TIMEOUT_GRACE_SECONDS", "45")
    monkeypatch.setattr(httpx, "Client", _InferenceFakeClient)
    _InferenceFakeClient.requests = []
    _InferenceFakeClient.timeout_chat = False
    st.cache_data.clear()

    app = AppTest.from_file(str(FRONTEND_APP), default_timeout=15).run()
    app.radio(key="sidebar_section").set_value("AI Workspace").run()

    app.text_area(key="chat_prompt").set_value("Say hello briefly")
    app.button(key="send_chat").click().run()
    assert any("Short chat response" in item.value for item in app.markdown)

    app.text_area(key="agent_request").set_value("Explain maintenance briefly")
    app.button(key="run_agent").click().run()
    assert any("Short agent response" in item.value for item in app.markdown)

    assert _InferenceFakeClient.requests == [("/chat", 345), ("/agent/run", 345)]
    assert not app.exception


def test_frontend_timeout_reports_that_backend_may_still_be_processing(
    monkeypatch,
) -> None:
    monkeypatch.setenv("SIH_API_URL", "http://mock-workbench")
    monkeypatch.setenv("INFERENCE_TIMEOUT_SECONDS", "300")
    monkeypatch.setenv("API_TIMEOUT_GRACE_SECONDS", "45")
    monkeypatch.setattr(httpx, "Client", _InferenceFakeClient)
    _InferenceFakeClient.requests = []
    _InferenceFakeClient.timeout_chat = True
    st.cache_data.clear()

    app = AppTest.from_file(str(FRONTEND_APP), default_timeout=15).run()
    app.radio(key="sidebar_section").set_value("AI Workspace").run()
    app.text_area(key="chat_prompt").set_value("Say hello briefly")
    app.button(key="send_chat").click().run()

    assert any(
        "Timed out waiting for an API response after 345 seconds" in item.value
        and "backend may still be processing" in item.value
        for item in app.error
    )
    assert not app.exception


def test_about_page_is_available_from_navigation(monkeypatch) -> None:
    monkeypatch.setenv("SIH_API_URL", "http://mock-workbench")
    monkeypatch.setattr(httpx, "Client", _FakeClient)
    st.cache_data.clear()
    app = AppTest.from_file(str(FRONTEND_APP), default_timeout=15).run()
    assert not app.exception
    assert app.radio(key="sidebar_section").options[-1] == "About"

    app.radio(key="sidebar_section").set_value("About").run()

    assert not app.exception
    assert app.header[0].value == "About"
    section_headings = "\n".join(item.value for item in app.subheader)
    assert all(
        section in section_headings
        for section in (
            "Project overview",
            "Key capabilities",
            "System architecture",
            "How to use the platform",
            "Technology stack",
            "Privacy and local processing",
        )
    )
    page_text = "\n".join(item.value for item in app.markdown)
    assert "LinearSVC" in page_text
    assert "MCP discovery and tool outcomes" in page_text


def test_mcp_pages_use_discovered_core_tools_and_arguments(monkeypatch) -> None:
    monkeypatch.setenv("SIH_API_URL", "http://mock-workbench")
    monkeypatch.setattr(httpx, "Client", _FakeClient)
    st.cache_data.clear()
    app = AppTest.from_file(str(FRONTEND_APP), default_timeout=15).run()
    assert not app.exception

    app.radio(key="sidebar_section").set_value("MCP Tools").run()
    assert not app.exception
    names = [tool["name"] for tool in _FakeClient.tools]
    assert app.selectbox(key="selected_mcp_tool").options == names[:-1]

    app.selectbox(key="selected_mcp_tool").select("search_knowledge_base").run()
    assert not app.exception
    assert app.text_area(key="mcp_input_search_knowledge_base_query")
    assert app.number_input(key="mcp_input_search_knowledge_base_limit").value == 3

    app.session_state["mcp_tool_result"] = {
        "tool": "classify_task",
        "result": {
            "result": {
                "label": "knowledge_retrieval",
                "model": "llama3.1:8b",
            }
        },
    }
    app.run()
    assert any("Predicted category:" in item.value for item in app.markdown)
    assert any("knowledge_retrieval" in item.value for item in app.markdown)

    app.radio(key="sidebar_section").set_value("AI Workspace").run()
    assert not app.exception
    agent_options = app.selectbox(key="agent_tool").options
    assert agent_options == ["None"] + names[:-1]
    app.selectbox(key="agent_tool").select("classify_task").run()
    assert not app.exception
    assert app.text_area(key="agent_input_classify_task_request")

    app.session_state["agent_result"] = {
        "predicted_task_category": "knowledge_retrieval",
        "selected_model": "llama3.1:8b",
        "execution_duration_ms": 10,
        "retrieved_sources": [],
        "tools_executed": [
            {
                "tool_name": "classify_task",
                "result": {
                    "result": {
                        "label": "knowledge_retrieval",
                        "model": "llama3.1:8b",
                    }
                },
            }
        ],
        "warnings": [],
        "final_answer": "Found the retrieval route.",
    }
    app.run()
    assert not app.exception
    assert any("Predicted category:" in item.value for item in app.markdown)
