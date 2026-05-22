"""Trade dataclass and BacktestResult container."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Trade:
    """Single trade lifecycle record.

    direction:   1 = long, -1 = short
    exit_reason: 'sl' | 'trailing' | 'time' | 'eod' | 'close_all'
    """

    direction: int
    entry_bar: int
    entry_price: float
    sl_price: float         # initial SL at open; mutated in-place by trailing stop each bar
    lot_size: float
    entry_equity: float     # equity when trade was opened (for pct PnL)
    exit_bar: int = -1
    exit_price: float = 0.0
    gross_pnl: float = 0.0
    commission: float = 0.0
    net_pnl: float = 0.0
    net_pnl_pct: float = 0.0
    exit_reason: str = ""
    is_open: bool = True


@dataclass
class BacktestResult:
    """Complete output from a Backtester.run() call."""

    trades: list[Trade]
    equity_curve: np.ndarray    # shape (n_bars + 1,); equity_curve[0] = initial
    n_bars: int
    metrics: dict = field(default_factory=dict)

    @property
    def total_trades(self) -> int:
        return self.metrics.get("total_trades", 0)
