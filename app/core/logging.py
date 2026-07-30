"""Logging setup: rotating file handler plus console, shared with uvicorn.

A ``request_id`` is attached to every record via a :class:`contextvars.ContextVar`
so lines belonging to one HTTP request can be grepped out of a busy log.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import sys
import uuid
from contextvars import ContextVar

from app.core.config import Settings

_request_id: ContextVar[str] = ContextVar("request_id", default="-")

CONSOLE_FORMAT = "%(asctime)s | %(levelname)-8s | %(request_id)s | %(name)s | %(message)s"


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]


def set_request_id(value: str) -> None:
    _request_id.set(value)


def get_request_id() -> str:
    return _request_id.get()


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = _request_id.get()
        return True


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "request_id": getattr(record, "request_id", "-"),
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(settings: Settings) -> None:
    """Configure the root logger. Safe to call more than once."""
    settings.logs_dir.mkdir(parents=True, exist_ok=True)

    formatter: logging.Formatter = (
        _JsonFormatter()
        if settings.log_json
        else logging.Formatter(CONSOLE_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    )
    id_filter = _RequestIdFilter()

    file_handler = logging.handlers.RotatingFileHandler(
        settings.log_path,
        maxBytes=settings.log_max_bytes,
        backupCount=settings.log_backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(id_filter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.addFilter(id_filter)

    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    root.setLevel(settings.log_level)
    root.addHandler(file_handler)
    root.addHandler(console_handler)

    # Let uvicorn's startup/error output flow into our handlers.
    for name in ("uvicorn", "uvicorn.error"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True

    # Silence uvicorn's access log: the request middleware already logs each
    # request with a request id and duration, and it skips /health so a probe
    # every few seconds does not bury the real traffic. uvicorn's own
    # access_log=False only clears handlers, which is not enough once the logger
    # propagates to our root handlers — propagation has to be cut here.
    access = logging.getLogger("uvicorn.access")
    access.handlers.clear()
    access.propagate = False

    # These are chatty at INFO and say nothing operationally useful.
    logging.getLogger("httpx").setLevel("WARNING")
    logging.getLogger("PIL").setLevel("WARNING")


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
