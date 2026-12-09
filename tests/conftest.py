"""Shared fixtures for the test suite."""

import pytest

_SETTINGS_ENVIRONMENT_VARIABLES = (
    "APP_NAME",
    "APP_ENV",
    "DEBUG",
    "API_HOST",
    "API_PORT",
    "BACKEND_API_URL",
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL_NAME",
    "INFERENCE_TIMEOUT_SECONDS",
    "DATABASE_URL",
    "LOG_LEVEL",
    "MAX_UPLOAD_SIZE_BYTES",
    "LOCAL_DATA_DIR",
)


@pytest.fixture
def clean_settings_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove setting overrides so tests can assert predictable defaults."""
    for variable in _SETTINGS_ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
