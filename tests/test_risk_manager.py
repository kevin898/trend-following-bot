"""Tests for RiskManager: hard rules, position sizing, circuit breaker.

All ASCII strings. No Unicode arrows or symbols.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from src.risk.risk_manager import (
    CONSECUTIVE_LOSS_PAUSE_HOURS,
    MAX_CONSECUTIVE_LOSSES,
    MAX_DAILY_LOSS_PCT,
    MAX_DRAWDOWN_PCT,
    MAX_OPEN_POSITIONS,
    MAX_PER_DIRECTION,
    MAX_WEEKLY_LOSS_PCT,
    SPREAD_FILTER_PTS,
    RiskManager,
)


def _make_rm(initial_equity: float = 10_000.0) -> RiskManager:
    return RiskManager(initial_equity=initial_equity)


def test_clean_entry_approved():
    """Fresh RiskManager: valid BUY entry is approved."""
    rm = _make_rm()
    approved, reason = rm.check_entry(direction=1, spread_pts=20.0, equity=10_000.0)
    assert approved is True
    assert reason == ""


def test_spread_filter_rejects():
    """Spread > SPREAD_FILTER_PTS is rejected."""
    rm = _make_rm()
    approved, reason = rm.check_entry(direction=1, spread_pts=35.0, equity=10_000.0)
    assert approved is False
    assert "spread" in reason


def test_news_blackout_rejects():
    """is_news_blackout=True is rejected."""
    rm = _make_rm()
    approved, reason = rm.check_entry(
        direction=1, spread_pts=20.0, equity=10_000.0, is_news_blackout=True
    )
    assert approved is False
    assert "news" in reason


def test_daily_loss_rejects():
    """Daily loss >= MAX_DAILY_LOSS_PCT blocks new entries."""
    rm = _make_rm(initial_equity=10_000.0)
    rm._day_start_equity = 10_000.0
    equity_now = 10_000.0 * (1.0 - MAX_DAILY_LOSS_PCT)
    approved, reason = rm.check_entry(direction=1, spread_pts=20.0, equity=equity_now)
    assert approved is False
    assert "daily" in reason


def test_weekly_loss_rejects():
    """Weekly loss >= MAX_WEEKLY_LOSS_PCT blocks entries."""
    rm = _make_rm(initial_equity=10_000.0)
    # For weekly check to fail but daily to pass:
    # daily_loss = (day_start - equity) / day_start must be < 0.02
    # weekly_loss = (week_start - equity) / week_start must be >= 0.04
    # If equity = 9800 (0.2% daily loss from 10k):
    # daily_loss = (10000 - 9800) / 10000 = 200/10000 = 0.02 (exactly at threshold)
    # We need < 0.02, so let's use equity = 9900:
    # daily_loss = (10000 - 9900) / 10000 = 0.01 < 0.02 PASS
    # For weekly: (week_start - 9900) / week_start = 0.04
    # week_start - 9900 = 0.04 * week_start
    # week_start - 0.04 * week_start = 9900
    # 0.96 * week_start = 9900
    # week_start = 10312.5
    rm._day_start_equity = 10_000.0
    rm._week_start_equity = 10_312.5
    equity_now = 9_900.0
    approved, reason = rm.check_entry(direction=1, spread_pts=20.0, equity=equity_now)
    assert approved is False
    assert "weekly" in reason


def test_drawdown_hard_stop():
    """Max drawdown >= MAX_DRAWDOWN_PCT blocks all entries."""
    rm = _make_rm(initial_equity=10_000.0)
    rm._equity_peak = 10_000.0
    equity_now = 10_000.0 * (1.0 - MAX_DRAWDOWN_PCT)
    approved, reason = rm.check_entry(direction=1, spread_pts=20.0, equity=equity_now)
    assert approved is False
    assert "drawdown" in reason


def test_max_open_positions_rejects():
    """MAX_OPEN_POSITIONS reached: new entry is rejected."""
    rm = _make_rm()
    rm._open_count = MAX_OPEN_POSITIONS
    approved, reason = rm.check_entry(direction=1, spread_pts=20.0, equity=10_000.0)
    assert approved is False
    assert "position" in reason


def test_max_per_direction_rejects_same_side_allows_other():
    """MAX_PER_DIRECTION longs open: BUY rejected, SELL approved."""
    rm = _make_rm()
    rm._long_count = MAX_PER_DIRECTION
    rm._open_count = MAX_PER_DIRECTION
    approved_buy, reason_buy = rm.check_entry(direction=1, spread_pts=20.0, equity=10_000.0)
    assert approved_buy is False
    assert "long" in reason_buy
    approved_sell, _ = rm.check_entry(direction=-1, spread_pts=20.0, equity=10_000.0)
    assert approved_sell is True


def test_consecutive_losses_pause_and_expires():
    """5 consecutive losses trigger 4h pause; pause expires correctly."""
    rm = _make_rm()
    now = datetime(2026, 5, 23, 10, 0, tzinfo=timezone.utc)
    for _ in range(MAX_CONSECUTIVE_LOSSES):
        rm.on_position_closed(direction=1, is_win=False, now=now)

    approved, reason = rm.check_entry(
        direction=1, spread_pts=20.0, equity=10_000.0, now=now
    )
    assert approved is False
    assert "paused" in reason

    later = now + timedelta(hours=CONSECUTIVE_LOSS_PAUSE_HOURS + 0.1)
    approved_later, _ = rm.check_entry(
        direction=1, spread_pts=20.0, equity=10_000.0, now=later
    )
    assert approved_later is True


def test_circuit_breaker_daily_loss():
    """Daily loss >= 1.5% flips mode to PAPER."""
    rm = _make_rm(initial_equity=10_000.0)
    assert rm.mode == "LIVE"
    rm.update_equity(10_000.0 * (1.0 - 0.016))  # 1.6% daily loss
    assert rm.mode == "PAPER"


def test_compute_lot_trending_gt_ranging():
    """Trending regime produces higher lot than ranging for same inputs."""
    rm = _make_rm(initial_equity=10_000.0)
    lot_trend = rm.compute_lot(10_000.0, atr=15.0, lstm_confidence=0.5, regime="trending")
    lot_range = rm.compute_lot(10_000.0, atr=15.0, lstm_confidence=0.5, regime="ranging")
    assert lot_trend > lot_range
    assert lot_trend >= rm.min_lot
    assert lot_range >= rm.min_lot


def test_compute_lot_drawdown_throttle():
    """At 3% drawdown, lot is lower than at 0% drawdown."""
    rm = _make_rm(initial_equity=10_000.0)
    rm._equity_peak = 10_000.0
    lot_no_dd = rm.compute_lot(10_000.0, atr=15.0, lstm_confidence=0.5, regime="trending")
    lot_with_dd = rm.compute_lot(9_700.0, atr=15.0, lstm_confidence=0.5, regime="trending")
    assert lot_with_dd < lot_no_dd


def test_circuit_breaker_win_rate():
    """Rolling win rate < 40% after >=10 closed trades triggers PAPER mode."""
    rm = _make_rm()
    # 10 consecutive losses -> win rate = 0%
    for _ in range(10):
        rm.on_position_closed(1, False)
    rm.update_equity(10_000.0)
    assert rm.mode == "PAPER"
