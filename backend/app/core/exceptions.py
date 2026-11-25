"""Reusable application exceptions with safe client-facing messages."""


class ApplicationError(Exception):
    """Base exception for expected application errors."""

    status_code = 500

    def __init__(self, public_message: str) -> None:
        super().__init__(public_message)
        self.public_message = public_message


class InvalidRequestError(ApplicationError):
    """Raised when a request cannot be processed because its input is invalid."""

    status_code = 400


class ResourceNotFoundError(ApplicationError):
    """Raised when a requested resource does not exist."""

    status_code = 404


class PermissionDeniedError(ApplicationError):
    """Raised when a tool or operation is not permitted."""

    status_code = 403


class ServiceUnavailableError(ApplicationError):
    """Raised when a required local service is unavailable."""

    status_code = 503
