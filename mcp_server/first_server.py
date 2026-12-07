
"""Local MCP tools backed by the existing Workbench APIs."""

import httpx
from mcp.server.mcpserver import MCPServer

from backend.app.core.config import settings

mcp = MCPServer("SIH26117-Local-Server")


async def _backend_response(
    method: str,
    path: str,
    *,
    payload: dict[str, object] | None = None,
) -> httpx.Response:
    async with httpx.AsyncClient(
        base_url=settings.backend_api_url,
        timeout=10.0,
    ) as client:
        return await client.request(method, path, json=payload)


async def _backend_json(
    method: str,
    path: str,
    *,
    payload: dict[str, object] | None = None,
) -> object:
    response = await _backend_response(method, path, payload=payload)
    response.raise_for_status()
    try:
        return response.json()
    except ValueError as exc:
        raise RuntimeError("The Workbench API returned invalid JSON.") from exc


@mcp.tool()
def add_numbers(a: int, b: int) -> int:
    """Developer test tool: add two integers and return their sum."""
    return a + b


@mcp.tool()
def get_project_info() -> str:
    """Return information about the Sovereign AI Workbench."""
    return (
        "Project: SIH 26117 Sovereign AI Workbench\n"
        "Model Runtime: Ollama\n"
        "Protocol: Model Context Protocol\n"
        "Transport: STDIO\n"
        "Processing: Local"
    )


@mcp.tool()
async def get_system_status() -> dict[str, object]:
    """Check FastAPI and Ollama availability and report the configured Ollama model."""
    model = settings.ollama_model_name
    try:
        response = await _backend_response("GET", "/health")
    except httpx.RequestError:
        return {
            "fastapi_available": False,
            "ollama_available": None,
            "model": model,
            "detail": "The FastAPI health endpoint could not be reached.",
        }

    if response.status_code == 503:
        try:
            detail = response.json().get("detail", "Ollama is unavailable.")
        except (ValueError, AttributeError):
            detail = "Ollama is unavailable."
        return {
            "fastapi_available": True,
            "ollama_available": False,
            "model": model,
            "detail": str(detail),
        }
    if not response.is_success:
        return {
            "fastapi_available": True,
            "ollama_available": None,
            "model": model,
            "detail": f"The health endpoint returned HTTP {response.status_code}.",
        }
    try:
        health = response.json()
    except ValueError:
        health = None
    if not isinstance(health, dict):
        return {
            "fastapi_available": True,
            "ollama_available": None,
            "model": model,
            "detail": "The health endpoint returned an invalid response.",
        }
    return {
        "fastapi_available": health.get("status") == "ok",
        "ollama_available": health.get("ollama_status") == "available",
        "model": health.get("model", model),
    }


@mcp.tool()
async def list_indexed_documents() -> dict[str, object]:
    """List document metadata from the Workbench's existing indexed-document API."""
    documents = await _backend_json("GET", "/documents")
    if not isinstance(documents, list) or any(
        not isinstance(document, dict) for document in documents
    ):
        raise TypeError("The documents API returned an invalid document list.")
    return {"count": len(documents), "documents": documents}


@mcp.tool()
async def search_knowledge_base(query: str, limit: int = 3) -> dict[str, object]:
    """Search local indexed document passages; limit must be between 1 and 10."""
    normalized_query = query.strip()
    if not normalized_query or len(normalized_query) > 2000:
        raise ValueError("Query must contain 1 to 2000 non-whitespace characters.")
    if not 1 <= limit <= 10:
        raise ValueError("Limit must be between 1 and 10.")

    results = await _backend_json(
        "POST",
        "/rag/search",
        payload={"query": normalized_query, "limit": limit},
    )
    if not isinstance(results, dict) or not isinstance(results.get("results"), list):
        raise TypeError("The RAG API returned an invalid search response.")
    return results


@mcp.tool()
async def classify_task(request: str) -> dict[str, str]:
    """Classify a user request with the existing supervised model and return its route."""
    normalized_request = request.strip()
    if not normalized_request or len(normalized_request) > 20_000:
        raise ValueError("Request must contain 1 to 20000 non-whitespace characters.")

    result = await _backend_json(
        "POST",
        "/ml/classify",
        payload={"text": normalized_request},
    )
    if (
        not isinstance(result, dict)
        or not isinstance(result.get("label"), str)
        or not isinstance(result.get("model"), str)
    ):
        raise TypeError("The classifier API returned an invalid response.")
    return {"label": result["label"], "model": result["model"]}


if __name__ == "__main__":
    mcp.run(transport="stdio")
