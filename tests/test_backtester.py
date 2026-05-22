"""Tests for Backtester: simulation logic, SL, time stop, equity curve shape."""
from __future__ import annotations

import numpy as np
import pytest

from src.backtest.backtester import Backtester


def _make_arrays(n: int = 100, close_start: float = 2000.0):
    close = np.linspace(close_start, close_start + n, n)
    high = close + 5.0
    low = close - 5.0
    atr = np.full(n, 20.0)
    hours_utc = np.full(n, 10)  # London session (spread=20)
    return close, high, low, atr, hours_utc


def _flat_probs(n: int, p_up: float = 0.1, p_down: float = 0.1) -> np.ndarray:
    p_flat = 1.0 - p_up - p_down
    return np.column_stack([
        np.full(n, p_flat),
        np.full(n, p_up),
        np.full(n, p_down),
    ]).astype(np.float32)


def test_no_trades_when_below_confidence_threshold():
    """All probs below threshold -> no trades opened, equity unchanged."""
    n = 100
    close, high, low, atr, hours_utc = _make_arrays(n)
    probs = _flat_probs(n, p_up=0.20, p_down=0.10)  # p_up < threshold=0.50
    bt = Backtester(initial_equity=10_000.0, confidence_threshold=0.50)
    result = bt.run(close, high, low, atr, probs, hours_utc)
    assert result.total_trades == 0
    assert result.equity_curve[-1] == pytest.approx(10_000.0)


def test_long_trade_wins_on_rising_prices():
    """BUY signal on steadily rising prices -> equity grows."""
    n = 50
    close = np.linspace(2000.0, 2100.0, n)
    high = close + 5.0
    low = close - 2.0       # low never hits SL (entry=close+11, SL=entry-30=close-19; low < close-2 never below close-19)
    atr = np.full(n, 20.0)
    hours_utc = np.full(n, 10)
    probs = _flat_probs(n, p_up=0.80, p_down=0.05)
    bt = Backtester(
        initial_equity=10_000.0,
        confidence_threshold=0.25,
        max_bars_held=30,
        sl_atr_mult=1.5,
        slippage_pts=1.0,
        sl_slippage_pts=1.5,
    )
    result = bt.run(close, high, low, atr, probs, hours_utc)
    assert len(result.trades) >= 1
    assert result.equity_curve[-1] > 10_000.0


def test_sl_hit_reduces_equity():
    """BUY signal but price drops immediately -> SL hit -> net_pnl < 0."""
    n = 20
    # low goes 30 pts below close immediately, which is below SL (entry - 1.5*20=30)
    close = np.full(n, 2000.0)
    high = close + 2.0
    low = close - 35.0      # below sl_price = entry - 30
    atr = np.full(n, 20.0)
    hours_utc = np.full(n, 10)
    probs = _flat_probs(n, p_up=0.80, p_down=0.05)
    bt = Backtester(
        initial_equity=10_000.0,
        confidence_threshold=0.25,
        sl_atr_mult=1.5,
        slippage_pts=0.5,
        sl_slippage_pts=1.0,
    )
    result = bt.run(close, high, low, atr, probs, hours_utc)
    sl_trades = [t for t in result.trades if t.exit_reason == "sl"]
    assert len(sl_trades) >= 1
    assert all(t.net_pnl < 0 for t in sl_trades)


def test_time_stop_closes_trade():
    """Price stays flat (SL never hit), trade closed by max_bars_held."""
    n = 40
    close = np.full(n, 2000.0)
    high = close + 1.0
    low = close - 1.0       # never hits SL (entry - 30)
    atr = np.full(n, 20.0)
    hours_utc = np.full(n, 10)
    probs = _flat_probs(n, p_up=0.80, p_down=0.05)
    bt = Backtester(
        initial_equity=10_000.0,
        confidence_threshold=0.25,
        sl_atr_mult=1.5,
        max_bars_held=5,
    )
    result = bt.run(close, high, low, atr, probs, hours_utc)
    time_stops = [t for t in result.trades if t.exit_reason == "time"]
    assert len(time_stops) >= 1


def test_equity_curve_shape_and_initial_value():
    """equity_curve has n_bars+1 elements; equity_curve[0] = initial_equity."""
    n = 200
    close, high, low, atr, hours_utc = _make_arrays(n)
    probs = _flat_probs(n, p_up=0.80, p_down=0.05)
    bt = Backtester(initial_equity=10_000.0, confidence_threshold=0.25)
    result = bt.run(close, high, low, atr, probs, hours_utc)
    assert len(result.equity_curve) == n + 1
    assert result.n_bars == n
    assert result.equity_curve[0] == pytest.approx(10_000.0)
