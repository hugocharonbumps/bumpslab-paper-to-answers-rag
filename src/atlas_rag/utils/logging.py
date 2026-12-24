"""Structlog configuration: console output by default, JSON with ``LOG_FORMAT=json``."""

from __future__ import annotations

import logging
import os
import sys
from typing import TYPE_CHECKING, cast

import structlog

if TYPE_CHECKING:
    from structlog.types import Processor


def configure_logging(level: str | None = None, fmt: str | None = None) -> None:
    """Configure structlog to write to stderr.

    Args:
        level: Log level name (DEBUG, INFO, WARNING, ERROR). Defaults to the
            ``LOG_LEVEL`` environment variable, then INFO.
        fmt: Output format, ``"console"`` or ``"json"``. Defaults to the
            ``LOG_FORMAT`` environment variable, then ``"console"``.
    """
    level = (level or os.getenv("LOG_LEVEL") or "INFO").upper()
    fmt = (fmt or os.getenv("LOG_FORMAT") or "console").lower()

    timestamper = structlog.processors.TimeStamper(fmt="iso", utc=True)

    shared: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        timestamper,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if fmt == "json":
        renderer: Processor = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())

    structlog.configure(
        processors=[*shared, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(getattr(logging, level, logging.INFO)),
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a structured logger named ``name``."""
    return cast("structlog.stdlib.BoundLogger", structlog.get_logger(name))
