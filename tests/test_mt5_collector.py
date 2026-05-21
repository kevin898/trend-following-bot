"""Tests for src/data/mt5_collector.py with mocked MT5 module."""
from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.data.mt5_collector import MT5Collector, Timeframe


@pytest.fixture
def fake_rates() -> np.ndarray:
    """Synthetic MT5 rates array: 5 M15 bars."""
    dtype = [
        ("time", "i8"),
        ("open", "f8"), ("high", "f8"), ("low", "f8"), ("close", "f8"),
        ("tick_volume", "i8"), ("spread", "i4"), ("real_volume", "i8"),
    ]
    base = int(datetime(2026, 1, 1, 0, 0, tzinfo=UTC).timestamp())
    rows = []
    for i in range(5):
        rows.append((
            base + i * 900,  # 15-min increments
            2000.0 + i, 2010.0 + i, 1995.0 + i, 2005.0 + i,
            1000 + i * 10, 20, 0,
        ))
    return np.array(rows, dtype=dtype)


@pytest.fixture
def fake_mt5(fake_rates: np.ndarray) -> MagicMock:
    m = MagicMock()
    m.TIMEFRAME_M15 = 15
    m.TIMEFRAME_H1 = 60
    m.TIMEFRAME_H4 = 240
    m.copy_rates_range.return_value = fake_rates
    m.last_error.return_value = (0, "ok")
    return m


def test_fetch_bars_returns_dataframe(fake_mt5: MagicMock) -> None:
    collector = MT5Collector(mt5_module=fake_mt5)
    df = collector.fetch_bars(
        symbol="XAUUSD",
        timeframe=Timeframe.M15,
        date_from=datetime(2026, 1, 1, tzinfo=UTC),
        date_to=datetime(2026, 1, 2, tzinfo=UTC),
    )

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 5
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume", "spread"]
    assert df["timestamp"].dt.tz is not None  # tz-aware
    assert df["close"].iloc[0] == 2005.0


def test_fetch_bars_empty_returns_empty_dataframe(fake_mt5: MagicMock) -> None:
    fake_mt5.copy_rates_range.return_value = np.array([], dtype=[("time", "i8")])
    collector = MT5Collector(mt5_module=fake_mt5)
    df = collector.fetch_bars(
        symbol="XAUUSD",
        timeframe=Timeframe.M15,
        date_from=datetime(2026, 1, 1, tzinfo=UTC),
        date_to=datetime(2026, 1, 2, tzinfo=UTC),
    )
    assert df.empty
    assert list(df.columns) == ["timestamp", "open", "high", "low", "close", "volume", "spread"]


def test_fetch_bars_none_response_raises(fake_mt5: MagicMock) -> None:
    fake_mt5.copy_rates_range.return_value = None
    fake_mt5.last_error.return_value = (-3, "no data")
    collector = MT5Collector(mt5_module=fake_mt5)

    with pytest.raises(RuntimeError, match="no data"):
        collector.fetch_bars(
            symbol="XAUUSD",
            timeframe=Timeframe.M15,
            date_from=datetime(2026, 1, 1, tzinfo=UTC),
            date_to=datetime(2026, 1, 2, tzinfo=UTC),
        )


def test_save_to_parquet(tmp_path: Path, fake_mt5: MagicMock) -> None:
    collector = MT5Collector(mt5_module=fake_mt5)
    df = collector.fetch_bars(
        symbol="XAUUSD",
        timeframe=Timeframe.M15,
        date_from=datetime(2026, 1, 1, tzinfo=UTC),
        date_to=datetime(2026, 1, 2, tzinfo=UTC),
    )
    out = collector.save_to_parquet(df, tmp_path, symbol="XAUUSD", timeframe=Timeframe.M15)

    assert out.exists()
    assert out.suffix == ".parquet"
    reloaded = pd.read_parquet(out)
    assert len(reloaded) == 5
    assert reloaded["close"].iloc[0] == 2005.0


def test_timeframe_to_mt5_constant(fake_mt5: MagicMock) -> None:
    collector = MT5Collector(mt5_module=fake_mt5)
    assert collector._timeframe_const(Timeframe.M15) == 15
    assert collector._timeframe_const(Timeframe.H1) == 60
    assert collector._timeframe_const(Timeframe.H4) == 240
