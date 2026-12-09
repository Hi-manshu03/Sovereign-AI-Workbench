"""Local Ollama inference client."""

import asyncio
import logging
import time
from datetime import datetime, timezone

import httpx

from backend.app.core.config import Settings
from backend.app.core.exceptions import ServiceUnavailableError
from backend.app.schemas.ollama import ChatResponse, HealthResponse
from backend.app.services.model_router import MODEL_ROUTES

logger = logging.getLogger(__name__)
_INFERENCE_SEMAPHORE = asyncio.Semaphore(1)


async def check_ollama(config: Settings) -> HealthResponse:
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{config.ollama_base_url}/api/tags")
            response.raise_for_status()
    except httpx.TimeoutException:
        raise ServiceUnavailableError("Ollama health check timed out.") from None
    except httpx.HTTPStatusError as exc:
        raise ServiceUnavailableError(
            f"Ollama health check returned HTTP {exc.response.status_code}."
        ) from None
    except httpx.RequestError:
        raise ServiceUnavailableError(
            "Cannot connect to local Ollama. Confirm that Ollama is running."
        ) from None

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
    required_models = set(MODEL_ROUTES.values()) | {config.ollama_model_name}
    missing_models = sorted(required_models - available_models)
    if missing_models:
        raise ServiceUnavailableError(
            f"Configured Ollama models are unavailable: {', '.join(missing_models)}."
        )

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
    request_started_at = datetime.now(timezone.utc).isoformat()
    started_at = time.perf_counter()
    semaphore_wait_ms: int | None = None
    http_duration_ms: int | None = None
    outcome = "error"

    try:
        try:
            async with _INFERENCE_SEMAPHORE:
                semaphore_wait_ms = int((time.perf_counter() - started_at) * 1000)
                http_started_at = time.perf_counter()
                try:
                    async with httpx.AsyncClient(
                        timeout=config.inference_timeout_seconds
                    ) as client:
                        response = await client.post(
                            f"{config.ollama_base_url}/api/generate",
                            json=payload,
                        )
                        response.raise_for_status()
                finally:
                    http_duration_ms = int(
                        (time.perf_counter() - http_started_at) * 1000
                    )
        except httpx.TimeoutException as exc:
            logger.warning(
                "Ollama generation timed out",
                extra={
                    "ollama_model": selected_model,
                    "error_type": type(exc).__name__,
                    "timeout_seconds": config.inference_timeout_seconds,
                },
            )
            raise ServiceUnavailableError(
                "Local Ollama inference did not complete within "
                f"{config.inference_timeout_seconds:g} seconds."
            ) from None
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            logger.warning(
                "Ollama generation returned an HTTP error",
                extra={
                    "ollama_model": selected_model,
                    "error_type": type(exc).__name__,
                    "http_status": status_code,
                },
            )
            if status_code == 404:
                detail = f"Model '{selected_model}' was not found by Ollama."
            elif status_code == 503:
                detail = "Ollama is temporarily unavailable; retry after it recovers."
            else:
                detail = f"Ollama rejected the generation request (HTTP {status_code})."
            raise ServiceUnavailableError(detail) from None
        except httpx.RequestError as exc:
            logger.warning(
                "Cannot connect to local Ollama for generation",
                extra={
                    "ollama_model": selected_model,
                    "error_type": type(exc).__name__,
                },
            )
            raise ServiceUnavailableError(
                "Cannot connect to local Ollama. Confirm that Ollama is running."
            ) from None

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
        outcome = "success"
        return ChatResponse(
            response=answer,
            model=response_data.get("model", selected_model),
            latency_ms=latency_ms,
        )
    finally:
        logger.warning(
            (
                "Ollama generation diagnostics: model=%s request_started_at=%s "
                "semaphore_wait_ms=%s http_duration_ms=%s total_duration_ms=%s "
                "outcome=%s"
            ),
            selected_model,
            request_started_at,
            semaphore_wait_ms,
            http_duration_ms,
            int((time.perf_counter() - started_at) * 1000),
            outcome,
            extra={
                "ollama_model": selected_model,
                "request_started_at": request_started_at,
                "semaphore_wait_ms": semaphore_wait_ms,
                "http_duration_ms": http_duration_ms,
                "total_duration_ms": int((time.perf_counter() - started_at) * 1000),
                "outcome": outcome,
            },
        )
