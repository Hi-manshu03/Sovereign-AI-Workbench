"""Standard logging setup for application startup."""

import logging

from backend.app.core.config import Settings, settings

LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def configure_logging(config: Settings = settings) -> None:
    """Initialize standard logging with the configured level and format."""
    logging.basicConfig(
        level=getattr(logging, config.log_level),
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
    )
