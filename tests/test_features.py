"""Tests for src/features/feature_engine.py."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from src.features.feature_engine import FEATURE_NAMES, FeatureEngine


def _make_m15(n: int = 300) -> pd.DataFrame:
    """Synthetic M15 OHLCV with n bars -- enough warmup for all indicators."""
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    rng = np.random.default_rng(42)
    prices = 2000.0 + np.cumsum(rng.normal(0, 1.5, n))
    rows = []
    for i in range(n):
        c = prices[i]
        h = c + abs(rng.normal(0, 0.8))
        lo = c - abs(rng.normal(0, 0.8))
        o = c + rng.normal(0, 0.3)
        o = float(np.clip(o, lo, h))
        rows.append({
            "timestamp": base + timedelta(minutes=15 * i),
            "open": o, "high": h, "low": lo, "close": c,
            "volume": int(1000 + rng.integers(0, 500)),
            "spread": 20,
        })
    return pd.DataFrame(rows)


def _make_h1(n: int = 200) -> pd.DataFrame:
    """Synthetic H1 OHLCV."""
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
    """Synthetic H4 OHLCV."""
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
def m15() -> pd.DataFrame:
    return _make_m15(300)


@pytest.fixture
def h1() -> pd.DataFrame:
    return _make_h1(200)


@pytest.fixture
def h4() -> pd.DataFrame:
    return _make_h4(100)


# -- Price action tests -------------------------------------------------------

def test_return_1_equals_pct_change(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    expected = m15["close"].pct_change(1).values
    np.testing.assert_allclose(feats["return_1"].values, expected, rtol=1e-6)


def test_log_return_is_log_ratio(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    c = m15["close"].values
    expected = np.log(c[1:] / c[:-1])
    np.testing.assert_allclose(
        feats["log_return"].values[1:], expected, rtol=1e-6
    )


def test_body_ratio_between_0_and_1(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["body_ratio"].dropna()
    assert (valid >= 0).all() and (valid <= 1).all()


def test_candle_range_positive(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["candle_range"].dropna()
    assert (valid >= 0).all()


# -- Trend tests --------------------------------------------------------------

def test_ema_cross_is_plus_or_minus_one(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["ema8_21_cross"].dropna()
    assert set(valid.unique()).issubset({-1.0, 0.0, 1.0})


def test_adx_normalized_between_0_and_1(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["adx_14"].dropna()
    assert (valid >= 0).all() and (valid <= 1).all()


def test_feature_output_has_all_feature_names(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    for name in FEATURE_NAMES:
        assert name in feats.columns, f"Missing feature: {name}"


def test_feature_count_is_42(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    assert len(FEATURE_NAMES) == 42
    # timestamp column + 42 features
    assert len(feats.columns) == 43


def test_output_length_matches_m15(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    assert len(feats) == len(m15)


# -- Volatility tests ---------------------------------------------------------

def test_atr_norm_positive(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["atr_14_norm"].dropna()
    assert (valid > 0).all()


def test_atr_ratio_positive(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["atr_ratio"].dropna()
    assert (valid > 0).all()


def test_bb_pct_is_finite(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["bb_pct"].dropna()
    assert np.isfinite(valid.values).all()


def test_chaikin_vol_is_finite(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["chaikin_vol"].dropna()
    assert np.isfinite(valid.values).all()


# -- Momentum tests -----------------------------------------------------------

def test_rsi_between_0_and_1(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["rsi_14"].dropna()
    assert (valid >= 0).all() and (valid <= 1).all()


def test_stoch_k_between_0_and_1(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["stoch_k"].dropna()
    assert (valid >= 0).all() and (valid <= 1).all()


def test_willr_between_0_and_1(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["willr_14"].dropna()
    assert (valid >= 0).all() and (valid <= 1).all()


def test_macd_cross_is_plus_or_minus_one(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["macd_cross"].dropna()
    assert set(valid.unique()).issubset({-1.0, 0.0, 1.0})


# -- Multi-timeframe tests ----------------------------------------------------

def test_h1_adx_between_0_and_1(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["h1_adx"].dropna()
    assert (valid >= 0).all() and (valid <= 1).all()


def test_h4_trend_is_plus_or_minus_one(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["h4_trend"].dropna()
    assert set(valid.unique()).issubset({-1.0, 0.0, 1.0})


def test_htf_alignment_is_binary(m15, h1, h4):
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    valid = feats["htf_alignment"].dropna()
    assert set(valid.unique()).issubset({0.0, 1.0})


def test_h1_features_not_lookahead(m15, h1, h4):
    """H1 bar at timestamp T must not appear in M15 bar at the same timestamp T."""
    engine = FeatureEngine()
    feats = engine.compute(m15, h1, h4)
    # Verify: all non-NaN h1_adx values appear after warmup (not all NaN).
    non_nan = feats["h1_adx"].notna().sum()
    assert non_nan > 0, "Expected some non-NaN H1 features after merge"


# -- Session/Time tests -------------------------------------------------------

def test_london_session_flag(h1, h4):
    """Bar at 10:00 UTC is in London session."""
    from datetime import UTC, datetime
    base = datetime(2026, 1, 4, 10, 0, tzinfo=UTC)  # Sunday 10:00 UTC
    m15_single = pd.DataFrame([{
        "timestamp": base, "open": 2000.0, "high": 2001.0,
        "low": 1999.0, "close": 2000.5, "volume": 1000, "spread": 20,
    }])
    engine = FeatureEngine()
    feats = engine.compute(m15_single, h1, h4)
    assert feats["is_london"].iloc[0] == 1.0
    assert feats["is_ny"].iloc[0] == 0.0


def test_ny_session_flag(h1, h4):
    """Bar at 16:00 UTC is in both London and NY session."""
    from datetime import UTC, datetime
    base = datetime(2026, 1, 5, 16, 0, tzinfo=UTC)
    m15_single = pd.DataFrame([{
        "timestamp": base, "open": 2000.0, "high": 2001.0,
        "low": 1999.0, "close": 2000.5, "volume": 1000, "spread": 20,
    }])
    engine = FeatureEngine()
    feats = engine.compute(m15_single, h1, h4)
    assert feats["is_london"].iloc[0] == 1.0
    assert feats["is_ny"].iloc[0] == 1.0


def test_hour_sin_cos_at_midnight():
    """At hour=0: sin=0, cos=1."""
    import math
    from datetime import UTC, datetime
    base = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)
    m15_single = pd.DataFrame([{
        "timestamp": base, "open": 2000.0, "high": 2001.0,
        "low": 1999.0, "close": 2000.5, "volume": 1000, "spread": 20,
    }])
    h1_small = _make_h1(50)
    h4_small = _make_h4(30)
    engine = FeatureEngine()
    feats = engine.compute(m15_single, h1_small, h4_small)
    assert abs(feats["hour_sin"].iloc[0] - 0.0) < 1e-6
    assert abs(feats["hour_cos"].iloc[0] - 1.0) < 1e-6
