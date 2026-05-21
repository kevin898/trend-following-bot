"""Tests for src/features/label_generator.py."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from src.features.label_generator import LabelGenerator


def _make_bars(prices: list[float], base_atr: float = 10.0) -> pd.DataFrame:
    """Create synthetic bars with given close prices and fixed ATR-like range."""
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    rows = []
    for i, p in enumerate(prices):
        rows.append({
            "timestamp": base + timedelta(minutes=15 * i),
            "open": p, "high": p + base_atr, "low": p - base_atr,
            "close": p, "volume": 1000, "spread": 20,
        })
    return pd.DataFrame(rows)


def test_up_label_when_future_high_exceeds_tp():
    """UP label when future high >= close + 1.5*ATR without hitting SL first."""
    prices = [2000.0] * 25
    atr_approx = 5.0
    rows = []
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    for i, p in enumerate(prices):
        hl = atr_approx
        rows.append({
            "timestamp": base + timedelta(minutes=15 * i),
            "open": p, "high": p + hl, "low": p - hl,
            "close": p, "volume": 1000, "spread": 20,
        })
    # Bar 3 has a big upward spike (ATR ~10, TP = 2000 + 1.5*10 = 2015; spike to 2050 >> 2015)
    rows[3]["high"] = 2000.0 + 50.0
    df = pd.DataFrame(rows)

    gen = LabelGenerator()
    labels = gen.generate(df, lookahead_bars=6, tp_atr_multiple=1.5, sl_atr_multiple=1.0)
    assert labels.iloc[0] == LabelGenerator.UP


def test_down_label_when_future_low_below_tp():
    """DOWN label when future low <= close - 1.5*ATR without hitting SL first."""
    prices = [2000.0] * 25
    rows = []
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    for i, p in enumerate(prices):
        rows.append({
            "timestamp": base + timedelta(minutes=15 * i),
            "open": p, "high": p + 5.0, "low": p - 5.0,
            "close": p, "volume": 1000, "spread": 20,
        })
    # Bar 3 has a big downward spike (ATR ~10, TP_dn = 2000 - 1.5*10 = 1985; spike to 1950 << 1985)
    rows[3]["low"] = 2000.0 - 50.0
    df = pd.DataFrame(rows)

    gen = LabelGenerator()
    labels = gen.generate(df, lookahead_bars=6, tp_atr_multiple=1.5, sl_atr_multiple=1.0)
    assert labels.iloc[0] == LabelGenerator.DOWN


def test_flat_label_when_no_threshold_breached():
    """FLAT label when price moves sideways within ATR band."""
    prices = [2000.0] * 20
    rows = []
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    for i, p in enumerate(prices):
        rows.append({
            "timestamp": base + timedelta(minutes=15 * i),
            "open": p, "high": p + 2.0, "low": p - 2.0,
            "close": p, "volume": 1000, "spread": 20,
        })
    df = pd.DataFrame(rows)

    gen = LabelGenerator()
    labels = gen.generate(df, lookahead_bars=6, tp_atr_multiple=1.5, sl_atr_multiple=1.0)
    # With tiny range, ATR ~= 4, TP = 2000 + 6 = 2006; max high = 2002 < 2006 -> FLAT
    assert labels.iloc[0] == LabelGenerator.FLAT


def test_last_lookahead_bars_are_nan():
    """Last lookahead_bars rows cannot have labels."""
    df = _make_bars([2000.0 + i for i in range(50)])
    gen = LabelGenerator()
    labels = gen.generate(df, lookahead_bars=6)
    assert labels.iloc[-6:].isna().all()
    assert labels.iloc[:-6].notna().any()


def test_labels_only_valid_values():
    """All non-NaN labels must be 0 (FLAT), 1 (UP), or 2 (DOWN)."""
    df = _make_bars([2000.0 + i * 0.5 for i in range(100)])
    gen = LabelGenerator()
    labels = gen.generate(df, lookahead_bars=6)
    valid = labels.dropna()
    assert set(valid.unique()).issubset({0.0, 1.0, 2.0})


def test_output_is_series_with_same_index():
    """Output must be a Series aligned to the input DataFrame index."""
    df = _make_bars([2000.0] * 30)
    gen = LabelGenerator()
    labels = gen.generate(df, lookahead_bars=6)
    assert isinstance(labels, pd.Series)
    assert len(labels) == len(df)
    assert labels.index.tolist() == df.index.tolist()
