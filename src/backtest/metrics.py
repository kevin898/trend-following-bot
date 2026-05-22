"""Backtest performance metrics.

All metrics are derived from a list of closed Trade objects and an equity curve.
bars_per_year default: M15 bars in a trading year (approx 17520 = 4 * 24 * 365 / 2).
"""
from __future__ import annotations

import numpy as np

from src.backtest.trade import Trade


def compute_metrics(
    trades: list[Trade],
    equity_curve: np.ndarray,
    bars_per_year: int = 17_520,
) -> dict:
    """Compute standard backtest performance metrics.

    Args:
        trades:        list of closed Trade objects (is_open=False)
        equity_curve:  equity at each bar boundary, shape (n_bars + 1,)
        bars_per_year: M15 bars per trading year for annualization

    Returns:
        dict with keys:
            total_trades, win_rate, profit_factor,
            total_return_pct, annual_return_pct,
            sharpe_ratio, sortino_ratio, max_drawdown_pct,
            calmar_ratio, avg_pnl_pct, avg_hold_bars, n_bars
    """
    n_bars = len(equity_curve) - 1

    if not trades:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "total_return_pct": 0.0,
            "annual_return_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "calmar_ratio": 0.0,
            "avg_pnl_pct": 0.0,
            "avg_hold_bars": 0.0,
            "n_bars": n_bars,
        }

    wins = [t for t in trades if t.net_pnl > 0]
    losses = [t for t in trades if t.net_pnl <= 0]
    # Note: sums over net_pnl (post-commission) -> profit_factor is net profit factor
    net_wins = sum(t.net_pnl for t in wins)
    net_losses = abs(sum(t.net_pnl for t in losses))

    win_rate = len(wins) / len(trades)
    if net_losses > 0:
        profit_factor = net_wins / net_losses
    elif net_wins > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    initial_equity = float(equity_curve[0])
    final_equity = float(equity_curve[-1])
    if initial_equity > 0:
        total_return_pct = (final_equity - initial_equity) / initial_equity * 100.0
    else:
        total_return_pct = 0.0

    years = n_bars / bars_per_year if n_bars > 0 else 1.0
    if initial_equity > 0 and years > 0:
        try:
            annual_return_pct = ((final_equity / initial_equity) ** (1.0 / years) - 1.0) * 100.0
        except OverflowError:
            annual_return_pct = float("inf") if final_equity > initial_equity else float("-inf")
    else:
        annual_return_pct = 0.0

    # Bar-by-bar returns from equity curve
    bar_returns = np.diff(equity_curve) / equity_curve[:-1]
    bar_returns = bar_returns[np.isfinite(bar_returns)]

    sharpe_ratio = 0.0
    sortino_ratio = 0.0
    if len(bar_returns) > 1:
        std = float(bar_returns.std())
        ann = float(np.sqrt(bars_per_year))
        if std > 0:
            sharpe_ratio = float(bar_returns.mean() / std * ann)
        downside = bar_returns[bar_returns < 0]
        if len(downside) > 1:
            ds_std = float(downside.std())
            if ds_std > 0:
                sortino_ratio = float(bar_returns.mean() / ds_std * ann)

    # Max drawdown: largest peak-to-trough in equity curve
    running_max = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve - running_max) / running_max * 100.0
    max_drawdown_pct = float(abs(drawdowns.min()))

    calmar_ratio = annual_return_pct / max_drawdown_pct if max_drawdown_pct > 0 else 0.0

    avg_pnl_pct = float(np.mean([t.net_pnl_pct for t in trades])) * 100.0
    avg_hold_bars = float(np.mean([t.exit_bar - t.entry_bar for t in trades]))

    return {
        "total_trades": len(trades),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "total_return_pct": total_return_pct,
        "annual_return_pct": annual_return_pct,
        "sharpe_ratio": sharpe_ratio,
        "sortino_ratio": sortino_ratio,
        "max_drawdown_pct": max_drawdown_pct,
        "calmar_ratio": calmar_ratio,
        "avg_pnl_pct": avg_pnl_pct,
        "avg_hold_bars": avg_hold_bars,
        "n_bars": n_bars,
    }
