"""Pytest fixtures shared across all tests."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Ensure src is importable
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture
def tmp_data_dir(tmp_path: Path) -> Path:
    """Temporary data directory with raw/processed subdirs."""
    (tmp_path / "raw").mkdir()
    (tmp_path / "processed").mkdir()
    return tmp_path


@pytest.fixture
def mock_mt5_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set fake MT5 credentials in env."""
    monkeypatch.setenv("MT5_LOGIN", "99999999")
    monkeypatch.setenv("MT5_PASSWORD", "fake_password")
    monkeypatch.setenv("MT5_SERVER", "Fake-Demo")
