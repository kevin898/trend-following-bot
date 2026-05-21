"""Integration-style test for the CLI orchestration. Uses CliRunner + mocked MT5."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

from click.testing import CliRunner

from scripts.download_history import cli


def test_cli_downloads_all_timeframes(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MT5_LOGIN", "99999999")
    monkeypatch.setenv("MT5_PASSWORD", "x")
    monkeypatch.setenv("MT5_SERVER", "Fake-Demo")

    # Create minimal settings.yaml in tmp_path
    settings_yaml = tmp_path / "settings.yaml"
    settings_yaml.write_text("""
project: {name: test, version: '0.1'}
paths: {data_raw: data/raw, data_processed: data/processed, models: data/models, logs: logs}
trading: {primary_symbol: XAUUSD, symbols: [XAUUSD], timeframes: [M15, H1, H4]}
mt5: {connection_timeout_ms: 60000, retry_attempts: 3, retry_delay_sec: 2}
data_collection: {history_years: 1, batch_size: 100000, default_start_year: 2025}
database: {url: 'sqlite:///test.db', echo: false}
logging: {level: INFO, rotation: 10 MB, retention: 30 days}
""")

    fake_mt5 = MagicMock()
    fake_mt5.initialize.return_value = True
    fake_mt5.login.return_value = True
    fake_mt5.last_error.return_value = (0, "ok")
    fake_mt5.account_info.return_value = MagicMock(login=99999999, server="Fake", balance=10000)
    fake_mt5.TIMEFRAME_M15 = 15
    fake_mt5.TIMEFRAME_H1 = 60
    fake_mt5.TIMEFRAME_H4 = 240

    import numpy as np
    dtype = [("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"),
             ("close", "f8"), ("tick_volume", "i8"), ("spread", "i4"), ("real_volume", "i8")]
    fake_mt5.copy_rates_range.return_value = np.array(
        [(1735689600, 2000, 2010, 1995, 2005, 1000, 20, 0)], dtype=dtype
    )

    out_dir = tmp_path / "out"
    runner = CliRunner()

    with patch("scripts.download_history._import_mt5", return_value=fake_mt5):
        result = runner.invoke(cli, [
            "--symbol", "XAUUSD",
            "--years", "1",
            "--settings", str(settings_yaml),
            "--output", str(out_dir),
        ])

    assert result.exit_code == 0, result.output
    assert (out_dir / "XAUUSD_M15.parquet").exists()
    assert (out_dir / "XAUUSD_H1.parquet").exists()
    assert (out_dir / "XAUUSD_H4.parquet").exists()
