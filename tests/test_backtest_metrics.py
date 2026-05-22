"""Tests for compute_metrics(): win rate, profit factor, drawdown, return."""
from __future__ import annotations

import numpy as np
import pytest

from src.backtest.metrics import compute_metrics
from src.backtest.trade import Trade


def _trade(net_pnl: float, entry_bar: int = 0, exit_bar: int = 5) -> Trade:
    entry_equity = 10_000.0
    return Trade(
        direction=1,
        entry_bar=entry_bar,
        entry_price=2000.0,
        sl_price=1985.0,
        lot_size=0.01,
        entry_equity=entry_equity,
        exit_bar=exit_bar,
        exit_price=2005.0,
        gross_pnl=net_pnl + 0.07,
        commission=0.07,
        net_pnl=net_pnl,
        net_pnl_pct=net_pnl / entry_equity,
        exit_reason="time",
        is_open=False,
    )


def test_empty_trades_all_zero():
    """No trades -> all zero metrics, n_bars correct."""
    equity_curve = np.array([10_000.0, 10_000.0, 10_000.0])
    m = compute_metrics([], equity_curve)
    assert m["total_trades"] == 0
    assert m["win_rate"] == pytest.approx(0.0)
    assert m["profit_factor"] == pytest.approx(0.0)
    assert m["total_return_pct"] == pytest.approx(0.0)
    assert m["n_bars"] == 2


def test_win_rate_three_of_five():
    """3 wins, 2 losses -> win_rate = 0.60."""
    trades = [
        _trade(100.0),
        _trade(50.0),
        _trade(200.0),
        _trade(-80.0),
        _trade(-40.0),
    ]
    equity_curve = np.array([10_000.0] * 6)
    m = compute_metrics(trades, equity_curve)
    assert m["total_trades"] == 5
    assert m["win_rate"] == pytest.approx(0.60)


def test_profit_factor_two_to_one():
    """gross_wins=300, gross_losses=150 -> profit_factor=2.0."""
    trades = [
        _trade(300.0),
        _trade(-100.0),
        _trade(-50.0),
    ]
    equity_curve = np.linspace(10_000.0, 10_150.0, 4)
    m = compute_metrics(trades, equity_curve)
    assert m["profit_factor"] == pytest.approx(2.0)


def test_max_drawdown_twenty_five_percent():
    """Equity: 10000->12000->9000->11000 -> max_dd=25%."""
    equity_curve = np.array([10_000.0, 12_000.0, 9_000.0, 11_000.0])
    trades = [_trade(1_000.0)]
    m = compute_metrics(trades, equity_curve)
    # (12000-9000)/12000 * 100 = 25%
    assert m["max_drawdown_pct"] == pytest.approx(25.0)


def test_total_return_ten_percent():
    """Final equity 11000 from 10000 initial -> total_return_pct = 10.0."""
    equity_curve = np.array([10_000.0, 10_500.0, 11_000.0])
    trades = [_trade(1_000.0)]
    m = compute_metrics(trades, equity_curve)
    assert m["total_return_pct"] == pytest.approx(10.0)
