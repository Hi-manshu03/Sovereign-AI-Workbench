"""Tests for safe API error responses."""

from fastapi.testclient import TestClient

from backend.app.core.config import Settings
from backend.app.core.exceptions import ResourceNotFoundError
from backend.app.main import create_app


def test_application_error_returns_safe_message() -> None:
    app = create_app(Settings())

    @app.get("/missing")
    async def missing_resource() -> None:
        raise ResourceNotFoundError("The requested resource was not found.")

    response = TestClient(app).get("/missing")

    assert response.status_code == 404
    assert response.json() == {"detail": "The requested resource was not found."}


def test_unexpected_error_does_not_expose_exception_details() -> None:
    app = create_app(Settings(debug=True))

    @app.get("/failure")
    async def fail() -> None:
        raise RuntimeError("sensitive exception details")

    response = TestClient(app).get("/failure")

    assert response.status_code == 500
    assert response.json() == {"detail": "An internal error occurred."}
    assert "sensitive exception details" not in response.text
