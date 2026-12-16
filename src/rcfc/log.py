"""Logging setup: readable console output plus optional JSON-lines files.

The JSON-lines file is meant for later analysis (latency, faults, experiment runs):
one JSON object per line, with a ``run_id`` shared by every record of a process run.
Extra structured fields can be attached with ``logger.info("msg", extra={"data": {...}})``.
"""

from __future__ import annotations

import json
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rcfc.config import LoggingConfig

ROOT_LOGGER_NAME = "rcfc"
_CONSOLE_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def new_run_id() -> str:
    """Return a sortable, unique id for one process run, e.g. ``20261216T080341Z-1a2b3c``."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


class JsonLinesFormatter(logging.Formatter):
    """Format each record as a single JSON object."""

    def __init__(self, run_id: str) -> None:
        super().__init__()
        self.run_id = run_id

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "run_id": self.run_id,
        }
        data = getattr(record, "data", None)
        if data is not None:
            payload["data"] = data
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str, ensure_ascii=False)


def setup_logging(config: LoggingConfig, run_id: str | None = None) -> Path | None:
    """Configure the ``rcfc`` logger. Returns the JSON log file path, if any.

    Safe to call more than once: handlers from a previous call are replaced.
    """
    run_id = run_id or new_run_id()
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    logger.setLevel(config.level)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_CONSOLE_FORMAT))
    logger.addHandler(console)

    log_path: Path | None = None
    if config.directory is not None:
        config.directory.mkdir(parents=True, exist_ok=True)
        log_path = config.directory / f"{run_id}.jsonl"
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(JsonLinesFormatter(run_id))
        logger.addHandler(file_handler)

    return log_path


def get_logger(name: str) -> logging.Logger:
    """Return a child of the ``rcfc`` logger, e.g. ``get_logger(__name__)``."""
    if name == ROOT_LOGGER_NAME or name.startswith(ROOT_LOGGER_NAME + "."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")
