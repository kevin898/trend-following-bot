"""Tests for src/config.py — Pydantic settings loader."""
from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.config import load_settings


def test_load_settings_from_yaml(tmp_path: Path, mock_mt5_env: None) -> None:
    yaml_content = """
project:
  name: test-bot
  version: 0.0.1
paths:
  data_raw: data/raw
  data_processed: data/processed
  models: data/models
  logs: logs
trading:
  primary_symbol: XAUUSD
  symbols: [XAUUSD]
  timeframes: [M15, H1, H4]
mt5:
  connection_timeout_ms: 60000
  retry_attempts: 3
  retry_delay_sec: 2
data_collection:
  history_years: 5
  batch_size: 100000
  default_start_year: 2021
database:
  url: sqlite:///test.db
  echo: false
logging:
  level: INFO
  rotation: 10 MB
  retention: 30 days
"""
    yaml_path = tmp_path / "settings.yaml"
    yaml_path.write_text(yaml_content)

    settings = load_settings(yaml_path=yaml_path)

    assert settings.project.name == "test-bot"
    assert settings.trading.primary_symbol == "XAUUSD"
    assert settings.trading.timeframes == ["M15", "H1", "H4"]
    assert settings.mt5.login == 99999999  # from env
    assert settings.mt5.password == "fake_password"


def test_settings_missing_mt5_credentials_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MT5_LOGIN", raising=False)
    monkeypatch.delenv("MT5_PASSWORD", raising=False)
    monkeypatch.delenv("MT5_SERVER", raising=False)

    yaml_path = tmp_path / "settings.yaml"
    yaml_path.write_text("project:\n  name: x\n  version: 0\n")

    with pytest.raises(ValidationError):
        load_settings(yaml_path=yaml_path)
