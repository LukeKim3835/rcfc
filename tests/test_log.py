import json
import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from rcfc.config import LoggingConfig
from rcfc.log import ROOT_LOGGER_NAME, get_logger, new_run_id, setup_logging


@pytest.fixture(autouse=True)
def _reset_logger() -> Iterator[None]:
    yield
    logger = logging.getLogger(ROOT_LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()


def test_json_lines_file_contains_structured_records(tmp_path: Path) -> None:
    log_path = setup_logging(LoggingConfig(directory=tmp_path), run_id="test-run")
    assert log_path == tmp_path / "test-run.jsonl"

    get_logger("robot").info("moved", extra={"data": {"joint": 1, "angle_rad": 0.5}})
    get_logger("robot").debug("hidden at INFO level")
    for handler in logging.getLogger(ROOT_LOGGER_NAME).handlers:
        handler.flush()

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["message"] == "moved"
    assert record["logger"] == "rcfc.robot"
    assert record["run_id"] == "test-run"
    assert record["data"] == {"joint": 1, "angle_rad": 0.5}


def test_file_logging_can_be_disabled() -> None:
    assert setup_logging(LoggingConfig(directory=None)) is None


def test_setup_is_idempotent(tmp_path: Path) -> None:
    setup_logging(LoggingConfig(directory=tmp_path))
    setup_logging(LoggingConfig(directory=tmp_path))
    assert len(logging.getLogger(ROOT_LOGGER_NAME).handlers) == 2  # console + file


def test_get_logger_namespaces_under_rcfc() -> None:
    assert get_logger("rcfc.safety").name == "rcfc.safety"
    assert get_logger("vision").name == "rcfc.vision"


def test_run_ids_are_unique() -> None:
    assert new_run_id() != new_run_id()
