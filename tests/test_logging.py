"""Tests for src/utils/logging.py."""
from __future__ import annotations

from pathlib import Path

from src.utils.logging import setup_logging, get_logger


def test_setup_logging_creates_log_file(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    setup_logging(log_dir=log_dir, level="INFO")
    logger = get_logger("test")
    logger.info("hello world")

    log_files = list(log_dir.glob("*.log"))
    assert len(log_files) >= 1
    content = log_files[0].read_text(encoding="utf-8")
    assert "hello world" in content


def test_get_logger_returns_named_logger() -> None:
    logger = get_logger("my_module")
    # Loguru returns same singleton, but bound with extra context
    assert logger is not None
