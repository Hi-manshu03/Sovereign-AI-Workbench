"""Local Ollama inference client."""

import time

import httpx

from backend.app.core.config import Settings
from backend.app.core.exceptions import ServiceUnavailableError
from backend.app.schemas.ollama import ChatResponse, HealthResponse


async def check_ollama(config: Settings) -> HealthResponse:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{config.ollama_base_url}/api/tags")
            response.raise_for_status()
    except (httpx.RequestError, httpx.HTTPStatusError):
        raise ServiceUnavailableError("The local Ollama service is unavailable.") from None

    try:
        tags = response.json()
    except (ValueError, httpx.ResponseNotRead):
        raise ServiceUnavailableError("Ollama returned an invalid response.") from None
    if not isinstance(tags, dict) or not isinstance(tags.get("models"), list):
        raise ServiceUnavailableError("Ollama returned an invalid response.")

    available_models = {
        model.get("name")
        for model in tags["models"]
        if isinstance(model, dict) and isinstance(model.get("name"), str)
    }
    if config.ollama_model_name not in available_models:
        raise ServiceUnavailableError("The configured Ollama model is unavailable.")

    return HealthResponse(
        status="ok",
        ollama_status="available",
        model=config.ollama_model_name,
    )


async def generate_chat(config: Settings, prompt: str, model: str | None) -> ChatResponse:
    selected_model = model or config.ollama_model_name
    payload = {
        "model": selected_model,
        "prompt": prompt,
        "stream": False,
    }
    started_at = time.perf_counter()

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{config.ollama_base_url}/api/generate",
                json=payload,
            )
            response.raise_for_status()
    except (httpx.RequestError, httpx.HTTPStatusError):
        raise ServiceUnavailableError("The local Ollama service is unavailable.") from None

    try:
        response_data = response.json()
    except (ValueError, httpx.ResponseNotRead):
        raise ServiceUnavailableError("Ollama returned an invalid response.") from None
    if not isinstance(response_data, dict):
        raise ServiceUnavailableError("Ollama returned an invalid response.")
    answer = response_data.get("response")
    if not isinstance(answer, str) or not answer:
        raise ServiceUnavailableError("Ollama returned an invalid response.")

    latency_ms = int((time.perf_counter() - started_at) * 1000)
    return ChatResponse(
        response=answer,
        model=response_data.get("model", selected_model),
        latency_ms=latency_ms,
    )
