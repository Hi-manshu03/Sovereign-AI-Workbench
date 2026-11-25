"""Capability-based local model routing."""

MODEL_ROUTES = {
    "general_question": "qwen3:8b",
    "coding_data_analysis": "qwen3:8b",
    "document_analysis": "llama3.1:8b",
    "knowledge_retrieval": "llama3.1:8b",
}


def route_model(task_label: str, default_model: str) -> str:
    if task_label not in MODEL_ROUTES:
        return default_model
    return MODEL_ROUTES[task_label]
