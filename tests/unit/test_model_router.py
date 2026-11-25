"""Tests for supervised classification routing."""

from backend.app.services.model_router import route_model


def test_model_routes() -> None:
    assert route_model("general_question", "fallback") == "qwen3:8b"
    assert route_model("coding_data_analysis", "fallback") == "qwen3:8b"
    assert route_model("document_analysis", "fallback") == "llama3.1:8b"
    assert route_model("knowledge_retrieval", "fallback") == "llama3.1:8b"


def test_unknown_label_uses_fallback() -> None:
    assert route_model("unknown", "qwen3:8b") == "qwen3:8b"
