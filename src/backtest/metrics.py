"""Stub metrics module -- replaced with full implementation in Task 2."""
from __future__ import annotations

import numpy as np

from src.backtest.trade import Trade


def compute_metrics(
    trades: list[Trade],
    equity_curve: np.ndarray,
    bars_per_year: int = 17_520,
) -> dict:
    """Stub: returns minimal metrics. Task 2 replaces this."""
    return {
        "total_trades": len(trades),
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
        "n_bars": len(equity_curve) - 1,
    }
