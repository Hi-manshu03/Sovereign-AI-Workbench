"""Tests for local Ollama request handling."""

import asyncio

import httpx
import pytest

from backend.app.core.config import Settings
from backend.app.core.exceptions import ServiceUnavailableError
from backend.app.services import ollama


def test_health_check_requires_both_routed_models(monkeypatch) -> None:
    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, *_args, **_kwargs):
            request = httpx.Request("GET", "http://localhost/api/tags")
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "qwen3:8b"},
                        {"name": "llama3.1:8b"},
                    ]
                },
                request=request,
            )

    monkeypatch.setattr(ollama.httpx, "AsyncClient", lambda **_kwargs: Client())

    result = asyncio.run(ollama.check_ollama(Settings()))

    assert result.ollama_status == "available"
    assert result.model == "qwen3:8b"


@pytest.mark.parametrize("missing_model", ["qwen3:8b", "llama3.1:8b"])
def test_health_check_rejects_either_missing_routed_model(
    monkeypatch,
    missing_model: str,
) -> None:
    models = [
        {"name": name}
        for name in ("qwen3:8b", "llama3.1:8b")
        if name != missing_model
    ]

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def get(self, *_args, **_kwargs):
            request = httpx.Request("GET", "http://localhost/api/tags")
            return httpx.Response(200, json={"models": models}, request=request)

    monkeypatch.setattr(ollama.httpx, "AsyncClient", lambda **_kwargs: Client())

    with pytest.raises(ServiceUnavailableError, match=missing_model):
        asyncio.run(ollama.check_ollama(Settings()))


@pytest.mark.parametrize(
    ("status_code", "message"),
    [
        (404, "Model 'missing:1b' was not found"),
        (503, "Ollama is temporarily unavailable"),
    ],
)
def test_generation_reports_http_errors_safely(
    monkeypatch,
    status_code: int,
    message: str,
    caplog,
) -> None:
    caplog.set_level("INFO", logger=ollama.__name__)

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, *_args, **_kwargs):
            request = httpx.Request("POST", "http://localhost/api/generate")
            response = httpx.Response(status_code, request=request)
            raise httpx.HTTPStatusError("not found", request=request, response=response)

    monkeypatch.setattr(ollama.httpx, "AsyncClient", lambda **_kwargs: Client())

    with pytest.raises(ServiceUnavailableError, match=message):
        asyncio.run(ollama.generate_chat(Settings(), "hello", "missing:1b"))

    error_record = next(
        record
        for record in caplog.records
        if record.msg == "Ollama generation returned an HTTP error"
    )
    assert error_record.ollama_model == "missing:1b"
    assert error_record.http_status == status_code
    diagnostics = next(
        record
        for record in caplog.records
        if record.getMessage().startswith("Ollama generation diagnostics: model=")
    )
    assert diagnostics.http_duration_ms is not None
    assert diagnostics.outcome == "error"


def test_generation_handles_request_timeout(monkeypatch, caplog) -> None:
    caplog.set_level("INFO", logger=ollama.__name__)
    config = Settings(inference_timeout_seconds=900)

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, *_args, **_kwargs):
            raise httpx.ReadTimeout("generation timed out")

    monkeypatch.setattr(ollama.httpx, "AsyncClient", lambda **_kwargs: Client())

    with pytest.raises(
        ServiceUnavailableError,
        match="Local Ollama inference did not complete within 900 seconds",
    ):
        asyncio.run(ollama.generate_chat(config, "hello", "qwen3:8b"))

    error_record = next(
        record for record in caplog.records if record.msg == "Ollama generation timed out"
    )
    assert error_record.ollama_model == "qwen3:8b"
    assert error_record.error_type == "ReadTimeout"
    assert error_record.timeout_seconds == 900
    diagnostics = next(
        record
        for record in caplog.records
        if record.getMessage().startswith("Ollama generation diagnostics: model=")
    )
    assert diagnostics.http_duration_ms is not None
    assert diagnostics.total_duration_ms >= diagnostics.http_duration_ms


def test_generation_uses_configured_timeout_for_ollama_client(monkeypatch) -> None:
    client_timeouts: list[float] = []

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, _url, *, json, **_kwargs):
            request = httpx.Request("POST", "http://localhost/api/generate")
            return httpx.Response(
                200,
                json={"response": "ok", "model": json["model"]},
                request=request,
            )

    def create_client(**kwargs):
        client_timeouts.append(kwargs["timeout"])
        return Client()

    monkeypatch.setattr(ollama.httpx, "AsyncClient", create_client)
    result = asyncio.run(
        ollama.generate_chat(
            Settings(inference_timeout_seconds=300),
            "hello",
            "qwen3:8b",
        )
    )

    assert client_timeouts == [300]
    assert result.response == "ok"


def test_generation_handles_connection_error(monkeypatch, caplog) -> None:
    caplog.set_level("INFO", logger=ollama.__name__)

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, *_args, **_kwargs):
            request = httpx.Request("POST", "http://localhost/api/generate")
            raise httpx.ConnectError("connection refused", request=request)

    monkeypatch.setattr(ollama.httpx, "AsyncClient", lambda **_kwargs: Client())

    with pytest.raises(
        ServiceUnavailableError,
        match="Cannot connect to local Ollama",
    ):
        asyncio.run(ollama.generate_chat(Settings(), "private prompt", "qwen3:8b"))

    error_record = next(
        record
        for record in caplog.records
        if record.msg == "Cannot connect to local Ollama for generation"
    )
    assert error_record.ollama_model == "qwen3:8b"
    assert error_record.error_type == "ConnectError"
    assert "private prompt" not in caplog.text


def test_generation_logs_separate_timings_without_content(monkeypatch, caplog) -> None:
    caplog.set_level("INFO", logger=ollama.__name__)
    monkeypatch.setattr(ollama, "_INFERENCE_SEMAPHORE", asyncio.Semaphore(1))

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, _url, *, json, **_kwargs):
            await asyncio.sleep(0.02)
            request = httpx.Request("POST", "http://localhost/api/generate")
            return httpx.Response(
                200,
                json={"response": "private generated response", "model": json["model"]},
                request=request,
            )

    monkeypatch.setattr(ollama.httpx, "AsyncClient", lambda **_kwargs: Client())

    async def run_with_semaphore_wait():
        await ollama._INFERENCE_SEMAPHORE.acquire()
        task = asyncio.create_task(
            ollama.generate_chat(Settings(), "private user input", "qwen3:8b")
        )
        try:
            await asyncio.sleep(0.02)
        finally:
            ollama._INFERENCE_SEMAPHORE.release()
        return await task

    result = asyncio.run(run_with_semaphore_wait())

    diagnostics = next(
        record
        for record in caplog.records
        if record.getMessage().startswith("Ollama generation diagnostics: model=")
    )
    assert diagnostics.ollama_model == "qwen3:8b"
    assert diagnostics.request_started_at
    assert diagnostics.semaphore_wait_ms >= 10
    assert diagnostics.http_duration_ms >= 10
    assert diagnostics.total_duration_ms >= (
        diagnostics.semaphore_wait_ms + diagnostics.http_duration_ms
    )
    assert diagnostics.outcome == "success"
    assert result.response == "private generated response"
    assert "private user input" not in caplog.text
    assert "private generated response" not in caplog.text


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"not json"),
        httpx.Response(200, json={"model": "qwen3:8b"}),
        httpx.Response(200, json={"response": "", "model": "qwen3:8b"}),
    ],
)
def test_generation_rejects_invalid_ollama_responses(monkeypatch, response) -> None:
    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, *_args, **_kwargs):
            request = httpx.Request("POST", "http://localhost/api/generate")
            return httpx.Response(
                response.status_code,
                content=response.content,
                headers=response.headers,
                request=request,
            )

    monkeypatch.setattr(ollama.httpx, "AsyncClient", lambda **_kwargs: Client())

    with pytest.raises(ServiceUnavailableError, match="invalid response"):
        asyncio.run(ollama.generate_chat(Settings(), "hello", "qwen3:8b"))


def test_qwen_and_llama_generation_runs_sequentially(monkeypatch) -> None:
    requested_models: list[str] = []

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, _url, *, json, **_kwargs):
            requested_models.append(json["model"])
            request = httpx.Request("POST", "http://localhost/api/generate")
            return httpx.Response(
                200,
                json={"response": "ok", "model": json["model"]},
                request=request,
            )

    monkeypatch.setattr(ollama.httpx, "AsyncClient", lambda **_kwargs: Client())

    async def run_sequentially():
        qwen = await ollama.generate_chat(Settings(), "first", "qwen3:8b")
        llama = await ollama.generate_chat(Settings(), "second", "llama3.1:8b")
        return qwen, llama

    qwen, llama = asyncio.run(run_sequentially())

    assert requested_models == ["qwen3:8b", "llama3.1:8b"]
    assert qwen.model == "qwen3:8b"
    assert llama.model == "llama3.1:8b"


def test_generation_requests_are_serialized(monkeypatch) -> None:
    active_requests = 0
    max_active_requests = 0

    class Client:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def post(self, *_args, **_kwargs):
            nonlocal active_requests, max_active_requests
            active_requests += 1
            max_active_requests = max(max_active_requests, active_requests)
            await asyncio.sleep(0.01)
            active_requests -= 1
            request = httpx.Request("POST", "http://localhost/api/generate")
            return httpx.Response(
                200,
                json={"response": "ok", "model": "qwen3:8b"},
                request=request,
            )

    monkeypatch.setattr(ollama.httpx, "AsyncClient", lambda **_kwargs: Client())

    async def run_requests():
        return await asyncio.gather(
            ollama.generate_chat(Settings(), "first", "qwen3:8b"),
            ollama.generate_chat(Settings(), "second", "qwen3:8b"),
        )

    responses = asyncio.run(run_requests())

    assert [response.response for response in responses] == ["ok", "ok"]
    assert max_active_requests == 1
