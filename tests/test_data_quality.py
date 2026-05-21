"""Tests for src/data/data_quality.py."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from src.data.data_quality import DataQualityPipeline, QualityReport


def _make_ohlcv(n: int = 20, base_price: float = 2000.0) -> pd.DataFrame:
    """Synthetic OHLCV DataFrame with n clean bars."""
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    rows = []
    for i in range(n):
        c = base_price + i * 0.5
        rows.append({
            "timestamp": base + timedelta(minutes=15 * i),
            "open": c - 0.1, "high": c + 0.5, "low": c - 0.5,
            "close": c, "volume": 1000 + i, "spread": 20,
        })
    return pd.DataFrame(rows)


def test_clean_returns_dataframe_and_report():
    df = _make_ohlcv(10)
    pipeline = DataQualityPipeline()
    cleaned, report = pipeline.clean(df)
    assert isinstance(cleaned, pd.DataFrame)
    assert isinstance(report, QualityReport)


def test_clean_removes_duplicate_timestamps():
    df = _make_ohlcv(5)
    df_dup = pd.concat([df, df.iloc[[2]]], ignore_index=True)
    assert len(df_dup) == 6

    pipeline = DataQualityPipeline()
    cleaned, report = pipeline.clean(df_dup)
    assert len(cleaned) == 5
    assert report.duplicates_removed == 1


def test_clean_removes_ohlc_violations():
    df = _make_ohlcv(5)
    # Row 2: high < low (impossible)
    df.loc[2, "high"] = df.loc[2, "low"] - 1.0
    pipeline = DataQualityPipeline()
    cleaned, report = pipeline.clean(df)
    assert report.ohlc_violations == 1
    assert len(cleaned) == 4


def test_clean_removes_spike_candles():
    df = _make_ohlcv(30)
    # Row 20: extreme candle (range = 1000 x normal)
    df.loc[20, "high"] = df.loc[20, "close"] + 5000.0
    df.loc[20, "low"] = df.loc[20, "close"] - 5000.0
    pipeline = DataQualityPipeline()
    cleaned, report = pipeline.clean(df)
    assert report.spikes_flagged == 1
    assert len(cleaned) == len(df) - 1


def test_clean_preserves_clean_data():
    df = _make_ohlcv(20)
    pipeline = DataQualityPipeline()
    cleaned, report = pipeline.clean(df)
    assert len(cleaned) == 20
    assert report.duplicates_removed == 0
    assert report.ohlc_violations == 0
    assert report.spikes_flagged == 0


def test_report_row_counts_correct():
    df = _make_ohlcv(10)
    pipeline = DataQualityPipeline()
    cleaned, report = pipeline.clean(df)
    assert report.rows_before == 10
    assert report.rows_after == len(cleaned)
