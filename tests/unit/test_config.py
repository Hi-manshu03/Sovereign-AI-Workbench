"""Tests for application configuration and logging setup."""

import logging
from pathlib import Path
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from backend.app.core.config import Settings
from backend.app.core.logging_config import (
    LOG_DATE_FORMAT,
    LOG_FORMAT,
    configure_logging,
)


def test_settings_load_safe_defaults(clean_settings_environment: None) -> None:
    config = Settings.from_environment()

    assert config.app_name == "SIH 26117 Sovereign Agentic AI Workbench"
    assert config.environment == "development"
    assert config.debug is False
    assert config.api_host == "127.0.0.1"
    assert config.api_port == 8000
    assert config.backend_api_url == "http://127.0.0.1:8000"
    assert config.ollama_base_url == "http://127.0.0.1:11434"
    assert config.ollama_model_name == "qwen3:8b"
    assert config.inference_timeout_seconds == 600
    assert config.database_url == "sqlite:///./data/sih26117.db"
    assert config.log_level == "INFO"
    assert config.max_upload_size_bytes == 10 * 1024 * 1024
    assert config.local_data_dir == Path("data")


def test_settings_read_environment_variables(
    clean_settings_environment: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("APP_NAME", "Test Workbench")
    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("API_HOST", "0.0.0.0")
    monkeypatch.setenv("API_PORT", "9000")
    monkeypatch.setenv("BACKEND_API_URL", "https://localhost:9001/")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("OLLAMA_MODEL_NAME", "local-model")
    monkeypatch.setenv("INFERENCE_TIMEOUT_SECONDS", "900")
    monkeypatch.setenv("DATABASE_URL", "sqlite:///./test.db")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("MAX_UPLOAD_SIZE_BYTES", "2048")
    monkeypatch.setenv("LOCAL_DATA_DIR", str(tmp_path))

    config = Settings.from_environment()

    assert config.app_name == "Test Workbench"
    assert config.environment == "testing"
    assert config.debug is True
    assert config.api_host == "0.0.0.0"
    assert config.api_port == 9000
    assert config.backend_api_url == "https://localhost:9001"
    assert config.ollama_base_url == "http://localhost:11434"
    assert config.ollama_model_name == "local-model"
    assert config.inference_timeout_seconds == 900
    assert config.database_url == "sqlite:///./test.db"
    assert config.log_level == "DEBUG"
    assert config.max_upload_size_bytes == 2048
    assert config.local_data_dir == tmp_path


@pytest.mark.parametrize("port", ["0", "65536", "not-a-port"])
def test_settings_reject_invalid_api_port(
    clean_settings_environment: None,
    monkeypatch: pytest.MonkeyPatch,
    port: str,
) -> None:
    monkeypatch.setenv("API_PORT", port)

    with pytest.raises(ValidationError):
        Settings.from_environment()


@pytest.mark.parametrize(
    "url",
    ["http://example.com:11434", "https://example.com", "ftp://127.0.0.1:11434"],
)
def test_settings_reject_non_local_ollama_urls(url: str) -> None:
    with pytest.raises(ValidationError):
        Settings(ollama_base_url=url)


def test_settings_accept_loopback_ollama_url() -> None:
    assert Settings(ollama_base_url="http://localhost:11434/").ollama_base_url == (
        "http://localhost:11434"
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com:8000",
        "ftp://127.0.0.1:8000",
        "http://user@127.0.0.1:8000",
        "http://127.0.0.1:99999",
    ],
)
def test_settings_reject_non_local_backend_urls(url: str) -> None:
    with pytest.raises(ValidationError):
        Settings(backend_api_url=url)


def test_settings_accept_loopback_backend_url() -> None:
    assert Settings(backend_api_url="http://localhost:9000/").backend_api_url == (
        "http://localhost:9000"
    )


@pytest.mark.parametrize("timeout", ["0", "-1", "3601", "nan"])
def test_settings_reject_invalid_inference_timeout(
    clean_settings_environment: None,
    monkeypatch: pytest.MonkeyPatch,
    timeout: str,
) -> None:
    monkeypatch.setenv("INFERENCE_TIMEOUT_SECONDS", timeout)

    with pytest.raises(ValidationError):
        Settings.from_environment()


def test_logging_uses_configured_level_and_format() -> None:
    config = Settings(log_level="DEBUG")

    with patch("backend.app.core.logging_config.logging.basicConfig") as basic_config:
        configure_logging(config)

    basic_config.assert_called_once_with(
        level=logging.DEBUG,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
    )
