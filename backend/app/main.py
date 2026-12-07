"""FastAPI application entry point."""

import logging
import traceback
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from backend.app.api.agent import create_agent_router
from backend.app.api.documents import create_document_router
from backend.app.api.mcp import create_mcp_router
from backend.app.api.ml import create_ml_router
from backend.app.api.ollama import create_ollama_router
from backend.app.core.config import Settings, settings
from backend.app.core.exceptions import ApplicationError
from backend.app.core.logging_config import configure_logging
from backend.app.services.rag import LocalRAGStore

logger = logging.getLogger(__name__)


def create_app(config: Settings = settings) -> FastAPI:
    """Create the API application without starting external services."""
    configure_logging(config)
    app = FastAPI(title=config.app_name, debug=config.debug)
    rag_store = LocalRAGStore(config)
    app.include_router(create_ollama_router(config))
    app.include_router(create_mcp_router(config))
    app.include_router(create_ml_router(config))
    app.include_router(create_document_router(config, rag_store))
    app.include_router(create_agent_router(config, rag_store))

    @app.middleware("http")
    async def safe_error_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        try:
            return await call_next(request)
        except ApplicationError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"detail": exc.public_message},
            )
        except Exception as exc:  # noqa: BLE001 - hide unexpected details from API clients
            stack_trace = "".join(traceback.format_tb(exc.__traceback__))
            logger.error(
                "Unhandled request error (%s)\n%s",
                type(exc).__name__,
                stack_trace.rstrip(),
            )
            return JSONResponse(
                status_code=500,
                content={"detail": "An internal error occurred."},
            )

    return app


app = create_app()
