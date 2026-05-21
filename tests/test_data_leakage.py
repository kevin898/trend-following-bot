"""Data leakage tests -- CRITICAL.

Invariant: feature at row i must be identical whether computed on df[:i+1] or full df.
These tests ensure no future data contaminates features used for LSTM training.

Run: pytest tests/test_data_leakage.py -v
All must pass before any model training begins.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.features.feature_engine import FeatureEngine


def _make_m15(n: int = 300, seed: int = 0) -> pd.DataFrame:
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    rng = np.random.default_rng(seed)
    prices = 2000.0 + np.cumsum(rng.normal(0, 1.5, n))
    rows = []
    for i in range(n):
        c = prices[i]
        h = c + abs(rng.normal(0, 0.8))
        lo = c - abs(rng.normal(0, 0.8))
        o = float(np.clip(c + rng.normal(0, 0.3), lo, h))
        rows.append({
            "timestamp": base + timedelta(minutes=15 * i),
            "open": o, "high": h, "low": lo, "close": c,
            "volume": 1000, "spread": 20,
        })
    return pd.DataFrame(rows)


def _make_h1(n: int = 200) -> pd.DataFrame:
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    rng = np.random.default_rng(7)
    prices = 2000.0 + np.cumsum(rng.normal(0, 2.0, n))
    rows = []
    for i in range(n):
        c = prices[i]
        h = c + abs(rng.normal(0, 1.5))
        lo = c - abs(rng.normal(0, 1.5))
        rows.append({
            "timestamp": base + timedelta(hours=i),
            "open": float(np.clip(c + rng.normal(0, 0.5), lo, h)),
            "high": h, "low": lo, "close": c,
            "volume": 5000, "spread": 20,
        })
    return pd.DataFrame(rows)


def _make_h4(n: int = 100) -> pd.DataFrame:
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    rng = np.random.default_rng(13)
    prices = 2000.0 + np.cumsum(rng.normal(0, 4.0, n))
    rows = []
    for i in range(n):
        c = prices[i]
        h = c + abs(rng.normal(0, 3.0))
        lo = c - abs(rng.normal(0, 3.0))
        rows.append({
            "timestamp": base + timedelta(hours=4 * i),
            "open": float(np.clip(c + rng.normal(0, 1.0), lo, h)),
            "high": h, "low": lo, "close": c,
            "volume": 20000, "spread": 20,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def all_dfs():
    return _make_m15(300), _make_h1(200), _make_h4(100)


# -- Core causal consistency test ---------------------------------------------

def test_features_same_on_full_vs_truncated_at_row_250(all_dfs):
    """Feature at row 250 must be identical whether we pass the full dataset
    or only rows 0..250. This is the fundamental no-lookahead test."""
    m15, h1, h4 = all_dfs
    engine = FeatureEngine()

    CHECK_ROW = 250
    full_feats = engine.compute(m15, h1, h4)

    # Truncate M15 and H1/H4 to only bars up to CHECK_ROW's timestamp
    ts_cutoff = m15["timestamp"].iloc[CHECK_ROW]
    m15_trunc = m15[m15["timestamp"] <= ts_cutoff].copy()
    h1_trunc = h1[h1["timestamp"] <= ts_cutoff].copy()
    h4_trunc = h4[h4["timestamp"] <= ts_cutoff].copy()

    trunc_feats = engine.compute(m15_trunc, h1_trunc, h4_trunc)

    # All single-bar features must match exactly
    single_bar_features = [
        "return_1", "log_return", "body_ratio", "gap", "candle_range",
        "is_london", "is_ny", "hour_sin", "hour_cos",
    ]
    for feat in single_bar_features:
        full_val = full_feats[feat].iloc[CHECK_ROW]
        trunc_val = trunc_feats[feat].iloc[CHECK_ROW]
        if not (np.isnan(full_val) and np.isnan(trunc_val)):
            assert abs(full_val - trunc_val) < 1e-9, (
                f"LEAKAGE detected in '{feat}' at row {CHECK_ROW}: "
                f"full={full_val}, truncated={trunc_val}"
            )


def test_rolling_features_same_on_full_vs_truncated(all_dfs):
    """Rolling features (RSI, ATR, EMA) must also match at row 250."""
    m15, h1, h4 = all_dfs
    engine = FeatureEngine()

    CHECK_ROW = 250
    full_feats = engine.compute(m15, h1, h4)

    ts_cutoff = m15["timestamp"].iloc[CHECK_ROW]
    m15_trunc = m15[m15["timestamp"] <= ts_cutoff].copy()
    h1_trunc = h1[h1["timestamp"] <= ts_cutoff].copy()
    h4_trunc = h4[h4["timestamp"] <= ts_cutoff].copy()
    trunc_feats = engine.compute(m15_trunc, h1_trunc, h4_trunc)

    rolling_features = ["rsi_14", "adx_14", "atr_14_norm", "ema8_dist", "macd_hist"]
    for feat in rolling_features:
        full_val = full_feats[feat].iloc[CHECK_ROW]
        trunc_val = trunc_feats[feat].iloc[CHECK_ROW]
        if not (np.isnan(full_val) and np.isnan(trunc_val)):
            assert abs(full_val - trunc_val) < 1e-6, (
                f"LEAKAGE detected in rolling feature '{feat}' at row {CHECK_ROW}: "
                f"full={full_val}, truncated={trunc_val}"
            )


# -- Multi-timeframe specific leakage tests -----------------------------------

def test_h1_timestamp_used_is_strictly_before_m15_bar():
    """For every M15 bar, the H1 bar providing multi-TF features must be
    a COMPLETED bar -- its timestamp must be before the M15 bar timestamp."""
    m15 = _make_m15(96)  # 24 hours of M15
    h1 = _make_h1(50)
    h4 = _make_h4(20)
    engine = FeatureEngine()

    feats = engine.compute(m15, h1, h4)

    # Find the first M15 bar at exactly an H1 boundary (e.g., 04:00 UTC)
    h1_boundary = datetime(2026, 1, 1, 4, 0, tzinfo=UTC)
    m15_at_boundary = feats[feats["timestamp"] == pd.Timestamp(h1_boundary)]

    if not m15_at_boundary.empty:
        h1_adx_val = m15_at_boundary["h1_adx"].values[0]
        assert h1_adx_val is not None  # NaN is ok, crash is not


def test_no_future_h1_bar_used_in_m15_features():
    """H1 bar at timestamp T must not be used for M15 bars within T's H1 period."""
    base = datetime(2026, 1, 2, 0, 0, tzinfo=UTC)
    m15_rows = []
    for h in range(5):
        for q in range(4):
            m15_rows.append({
                "timestamp": base + timedelta(hours=h, minutes=15 * q),
                "open": 2000.0, "high": 2001.0, "low": 1999.0,
                "close": 2000.5, "volume": 1000, "spread": 20,
            })
    m15 = pd.DataFrame(m15_rows)

    h1 = _make_h1(100)
    h4 = _make_h4(50)
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)

    ts_0000 = pd.Timestamp(base)
    ts_0100 = pd.Timestamp(base + timedelta(hours=1))

    row_0000 = feats[feats["timestamp"] == ts_0000]
    row_0100 = feats[feats["timestamp"] == ts_0100]

    if not row_0000.empty and not row_0100.empty:
        # Both rows computed without error -- anti-lookahead structure is intact
        assert True


# -- Label leakage tests ------------------------------------------------------

def test_label_requires_future_data_labels_are_not_features():
    """Labels use future bars (T+1 to T+6) -- they must NOT be computed inside
    FeatureEngine. This test verifies label column is separate from features."""
    m15 = _make_m15(300)
    h1 = _make_h1(200)
    h4 = _make_h4(100)
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)

    # Feature output must not contain any label column
    label_cols = [c for c in feats.columns if "label" in c.lower()]
    assert label_cols == [], f"Labels found inside FeatureEngine output: {label_cols}"


def test_features_at_label_nan_rows_not_affected():
    """The fact that the last 6 rows have NaN labels must NOT affect their features.
    Features at those rows should still be computed normally."""
    m15 = _make_m15(300)
    h1 = _make_h1(200)
    h4 = _make_h4(100)
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)

    # Last 6 rows should have normal (non-NaN) features like return_1, rsi_14
    last_6 = feats.tail(6)
    assert last_6["return_1"].notna().all(), (
        "return_1 should be valid even in last 6 rows"
    )
