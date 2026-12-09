"""Validated application settings loaded from environment variables."""

import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

_ENVIRONMENT_VARIABLES = {
    "app_name": "APP_NAME",
    "environment": "APP_ENV",
    "debug": "DEBUG",
    "api_host": "API_HOST",
    "api_port": "API_PORT",
    "backend_api_url": "BACKEND_API_URL",
    "ollama_base_url": "OLLAMA_BASE_URL",
    "ollama_model_name": "OLLAMA_MODEL_NAME",
    "inference_timeout_seconds": "INFERENCE_TIMEOUT_SECONDS",
    "database_url": "DATABASE_URL",
    "log_level": "LOG_LEVEL",
    "max_upload_size_bytes": "MAX_UPLOAD_SIZE_BYTES",
    "local_data_dir": "LOCAL_DATA_DIR",
}


class Settings(BaseModel):
    """Application configuration with conservative local-development defaults."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    app_name: str = "SIH 26117 Sovereign Agentic AI Workbench"
    environment: str = "development"
    debug: bool = False
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    backend_api_url: str = "http://127.0.0.1:8000"
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model_name: str = "qwen3:8b"
    inference_timeout_seconds: float = Field(default=600.0, gt=0, le=3600)
    database_url: str = "sqlite:///./data/sih26117.db"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    max_upload_size_bytes: int = Field(default=10 * 1024 * 1024, ge=1)
    local_data_dir: Path = Path("data")

    @field_validator("backend_api_url")
    @classmethod
    def validate_local_backend_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if (
            parsed.scheme not in {"http", "https"}
            or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path not in {"", "/"}
        ):
            raise ValueError("Backend API URL must target a local loopback host.")
        try:
            port = parsed.port
        except ValueError as exc:
            raise ValueError("Backend API URL contains an invalid port.") from exc
        if port is not None and not 1 <= port <= 65535:
            raise ValueError("Backend API URL contains an invalid port.")
        return value.rstrip("/")

    @field_validator("ollama_base_url")
    @classmethod
    def validate_local_ollama_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("Ollama URL must use HTTP or HTTPS.")
        if parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Ollama URL must target a local loopback host.")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Ollama URL must not contain credentials or fragments.")
        return value.rstrip("/")

    @classmethod
    def from_environment(cls) -> "Settings":
        """Create settings from the supported process environment variables."""
        values = {
            field_name: os.environ[variable_name]
            for field_name, variable_name in _ENVIRONMENT_VARIABLES.items()
            if variable_name in os.environ
        }
        if "log_level" in values:
            values["log_level"] = values["log_level"].upper()
        return cls.model_validate(values)


settings = Settings.from_environment()
