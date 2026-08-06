"""Structured logging configuration using Loguru."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

from loguru import logger

from .settings import settings


class InterceptHandler(logging.Handler):
    """Bridge standard-library log messages into Loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        frame, depth = logging.currentframe(), 2
        while frame and frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back  # type: ignore[assignment]
            depth += 1
        logger.opt(depth=depth, exception=record.exc_info).log(level, record.getMessage())


class JsonFormatter:
    """Serialize log records as newline-delimited JSON."""

    def __call__(self, record: dict[str, Any]) -> str:
        return json.dumps(record, default=str, ensure_ascii=False) + "\n"


def configure_logging() -> None:
    """Configure Loguru sinks based on current settings."""
    logger.remove()

    log_format = settings.log_format
    log_level = settings.log_level.upper()

    # Console sink
    if log_format == "json":
        logger.add(sys.stdout, format=JsonFormatter(), level=log_level)
    else:
        logger.add(
            sys.stdout,
            format=(
                "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                "<level>{message}</level>"
            ),
            level=log_level,
            colorize=True,
        )

    # File sink (always JSON for structured ingestion)
    log_path = settings.log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.add(
        str(log_path),
        format=JsonFormatter(),
        level=log_level,
        rotation="100 MB",
        retention="30 days",
        compression="gz",
    )

    # Route stdlib loggers through Loguru
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)

    # Silence noisy third-party loggers
    for name in ("uvicorn.access", "uvicorn.error", "httpx"):
        logging.getLogger(name).handlers = [InterceptHandler()]
        logging.getLogger(name).propagate = False

    logger.info("Logging configured", level=log_level, format=log_format)


def get_logger(name: str | None = None):
    """Return a Loguru logger, optionally namespaced."""
    return logger.bind(name=name or __name__)
