"""
Structured logging utilities for seismoforensics.

All pipeline stages use this module to emit JSON-structured log records.
This makes drop-rate and QC-rejection events machine-parseable for audit.

Usage::

    from seismoforensics.utils.logging import get_logger

    log = get_logger(__name__)
    log.info("waveform_skipped", event_id="us7000abc", reason="data_gap", station="BK.BKS")
"""

import json
import logging
import sys
from typing import Any


class _JSONFormatter(logging.Formatter):
    """Emit each log record as a single JSON line on stdout/stderr."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        # Attach any extra structured fields passed as kwargs
        for key, value in record.__dict__.items():
            if key not in (
                "name", "msg", "args", "levelname", "levelno", "pathname",
                "filename", "module", "exc_info", "exc_text", "stack_info",
                "lineno", "funcName", "created", "msecs", "relativeCreated",
                "thread", "threadName", "processName", "process", "message",
                "taskName",
            ):
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str, level: int = logging.INFO) -> "StructuredLogger":
    """Return a structured logger for the given module name.

    Args:
        name: Typically ``__name__`` of the calling module.
        level: Logging level (default INFO).

    Returns:
        A :class:`StructuredLogger` wrapping the standard library logger.
    """
    base = logging.getLogger(name)
    if not base.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(_JSONFormatter())
        base.addHandler(handler)
    base.setLevel(level)
    return StructuredLogger(base)


class StructuredLogger:
    """Thin wrapper around :class:`logging.Logger` that accepts keyword args
    as structured fields appended to every log record.

    Example::

        log.info("catalog_fetched", n_events=1234, magnitude_min=2.0)
    """

    def __init__(self, logger: logging.Logger) -> None:
        self._logger = logger

    def _log(self, level: int, event: str, **kwargs: Any) -> None:
        self._logger.log(level, event, extra=kwargs)

    def debug(self, event: str, **kwargs: Any) -> None:  # noqa: D102
        self._log(logging.DEBUG, event, **kwargs)

    def info(self, event: str, **kwargs: Any) -> None:  # noqa: D102
        self._log(logging.INFO, event, **kwargs)

    def warning(self, event: str, **kwargs: Any) -> None:  # noqa: D102
        self._log(logging.WARNING, event, **kwargs)

    def error(self, event: str, **kwargs: Any) -> None:  # noqa: D102
        self._log(logging.ERROR, event, **kwargs)

    def critical(self, event: str, **kwargs: Any) -> None:  # noqa: D102
        self._log(logging.CRITICAL, event, **kwargs)
