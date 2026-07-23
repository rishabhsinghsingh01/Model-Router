"""Centralized logging configuration.

Call `configure_logging()` once at application startup. The log level is read
from the LOG_LEVEL environment variable (default INFO).
"""

from __future__ import annotations

import logging
import os

_CONFIGURED = False

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def configure_logging() -> None:
    """Configure root logging idempotently from the LOG_LEVEL env var."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    logging.basicConfig(level=level, format=LOG_FORMAT)
    # Keep noisy third-party loggers at a sane level.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    _CONFIGURED = True
