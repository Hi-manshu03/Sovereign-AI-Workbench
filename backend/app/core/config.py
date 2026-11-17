"""Validated application settings loaded from environment variables."""

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

_ENVIRONMENT_VARIABLES = {
    "app_name": "APP_NAME",
    "environment": "APP_ENV",
    "debug": "DEBUG",
    "api_host": "API_HOST",
    "api_port": "API_PORT",
    "ollama_base_url": "OLLAMA_BASE_URL",
    "ollama_model_name": "OLLAMA_MODEL_NAME",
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
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model_name: str = "qwen3:8b"
    database_url: str = "sqlite:///./data/sih26117.db"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    max_upload_size_bytes: int = Field(default=10 * 1024 * 1024, ge=1)
    local_data_dir: Path = Path("data")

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
