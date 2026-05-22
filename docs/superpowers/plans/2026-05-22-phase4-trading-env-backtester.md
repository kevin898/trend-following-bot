# Phase 4: Trading Environment + Backtester Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a realistic backtester for XAU/USD that simulates spread/slippage/commission/trailing stops, and a Gymnasium-compatible trading environment that feeds the champion LSTM model's signals to a future RL agent.

**Architecture:** The champion LSTM (V1, val F1-macro=0.354) runs inference offline to produce per-bar probability arrays. The `Backtester` uses those probs plus raw OHLCV to simulate a full trading session with realistic market friction. The `TradingEnv` wraps the same data sources in a Gymnasium interface so a PPO agent can be trained in Phase 5.

**Tech Stack:** numpy, gymnasium>=0.29.0, torch (already installed), pytest; no new heavy deps.

---

## File Map

| File | Status | Responsibility |
|------|--------|----------------|
| `src/backtest/__init__.py` | CREATE | Package marker |
| `src/backtest/trade.py` | CREATE | `Trade` dataclass + `BacktestResult` |
| `src/backtest/backtester.py` | CREATE | `Backtester` — single-pass simulation |
| `src/backtest/metrics.py` | CREATE | `compute_metrics()` — performance stats |
| `src/envs/__init__.py` | CREATE | Package marker |
| `src/envs/trading_env.py` | CREATE | `TradingEnv` (Gymnasium) |
| `scripts/run_backtest.py` | CREATE | CLI: load champion, run backtest, print report |
| `tests/test_backtester.py` | CREATE | 5 unit tests for Backtester |
| `tests/test_backtest_metrics.py` | CREATE | 5 unit tests for compute_metrics |
| `tests/test_trading_env.py` | CREATE | 5 unit tests for TradingEnv |
| `pyproject.toml` | MODIFY | Add `gymnasium>=0.29.0` |

---

## Key Constants

Feature array column layout (48 cols total, from `build_features.py`):

```
indices 0-41:  FEATURE_NAMES (42 technical features)
index 42:      regime_trending   (HMM one-hot)
index 43:      regime_ranging
index 44:      regime_volatile
index 45:      regime_confidence
index 46:      account_equity_ratio
index 47:      account_floating_pnl
```

Selected market features for observation (10):
```python
MARKET_FEATURE_INDICES = [18, 14, 24, 25, 20, 8, 17, 33, 36, 37]
# atr_14_norm, adx_14, rsi_14, macd_hist, bb_pct,
# ema8_dist, ema50_slope, h1_adx, h4_trend, htf_alignment
```

Regime indices for observation (3):
```python
REGIME_INDICES = [42, 43, 44]
# regime_trending, regime_ranging, regime_volatile
```

XAU/USD contract constants:
- `point_value_per_lot = 100.0`  ($100 gain/loss per 1-lot per $1 price move)
- `commission_per_lot = 7.0`     ($7 round-turn per lot)

---

## Task 1: Trade Dataclass + Backtester Core

**Files:**
- Create: `src/backtest/__init__.py`
- Create: `src/backtest/trade.py`
- Create: `src/backtest/backtester.py`
- Test: `tests/test_backtester.py`

Note: `backtester.py` calls `compute_metrics()` from `src/backtest/metrics.py`. In Task 1 we create a stub `metrics.py` that returns a fixed dict; Task 2 replaces it with the real implementation.

- [ ] **Step 1: Add gymnasium to pyproject.toml**

Open `pyproject.toml` and add `"gymnasium>=0.29.0"` to the `dependencies` list (after `torchmetrics`):

```toml
    "torch>=2.2.0",
    "torchmetrics>=1.0.0",
    "gymnasium>=0.29.0",
```

Install it:
```
pip install "gymnasium>=0.29.0"
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_backtester.py`:

```python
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
    low = close - 2.0       # low never hits SL (entry - 1.5*ATR = entry - 30)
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
```

- [ ] **Step 3: Run tests to verify they fail**

```
pytest tests/test_backtester.py -v
```

Expected: 5 ERRORS (ImportError — modules don't exist yet)

- [ ] **Step 4: Create `src/backtest/__init__.py`**

```python
"""Backtesting engine for XAU/USD trend-following signals."""
```

- [ ] **Step 5: Create `src/backtest/trade.py`**

```python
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
    sl_price: float         # updated by trailing stop logic each bar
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
```

- [ ] **Step 6: Create stub `src/backtest/metrics.py`** (replaced in Task 2)

```python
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
```

- [ ] **Step 7: Create `src/backtest/backtester.py`**

```python
"""Realistic single-pass backtester for XAU/USD using LSTM probability signals.

Simulates:
- Variable spread by UTC session (Asian/London/NY)
- Fixed entry and SL slippage
- Commission: commission_per_lot USD per lot round-turn
- Trailing stop (breakeven at 1xATR, trail at 2x/3xATR)
- Time stop (close after max_bars_held bars)
- Risk-based position sizing

IMPORTANT: All strings are ASCII only -- no Unicode arrows or multiplication signs.
"""
from __future__ import annotations

import numpy as np

from src.backtest.metrics import compute_metrics
from src.backtest.trade import BacktestResult, Trade
from src.utils.logging import get_logger

log = get_logger(__name__)

# Spread in price points by UTC hour. 1 point = $1 per lot for XAU.
_SPREAD_BY_HOUR: dict[int, float] = {
    **{h: 35.0 for h in range(0, 8)},     # Asian
    **{h: 20.0 for h in range(8, 17)},    # London
    **{h: 25.0 for h in range(17, 22)},   # NY
    **{h: 30.0 for h in range(22, 24)},   # Late
}


class Backtester:
    """Single-pass backtest driven by LSTM probability signals.

    Args:
        initial_equity:          starting equity in USD
        base_risk_pct:           fraction of equity risked per trade (0.003 = 0.3%)
        point_value_per_lot:     USD gained per $1 price move per 1 lot (100 for XAU)
        commission_per_lot:      USD commission per lot round-turn
        min_lot:                 minimum trade size (lots)
        max_lot:                 maximum trade size (lots)
        sl_atr_mult:             SL = entry +/- sl_atr_mult * ATR
        confidence_threshold:    min directional probability to open a trade
        max_bars_held:           time stop: close trade after this many bars
        slippage_pts:            fixed entry/exit slippage in price points
        sl_slippage_pts:         extra slippage when SL is triggered
        seed:                    reserved for future stochastic slippage
    """

    def __init__(
        self,
        initial_equity: float = 10_000.0,
        base_risk_pct: float = 0.003,
        point_value_per_lot: float = 100.0,
        commission_per_lot: float = 7.0,
        min_lot: float = 0.01,
        max_lot: float = 1.0,
        sl_atr_mult: float = 1.5,
        confidence_threshold: float = 0.25,
        max_bars_held: int = 12,
        slippage_pts: float = 1.5,
        sl_slippage_pts: float = 2.0,
        seed: int = 42,
    ) -> None:
        self.initial_equity = initial_equity
        self.base_risk_pct = base_risk_pct
        self.point_value_per_lot = point_value_per_lot
        self.commission_per_lot = commission_per_lot
        self.min_lot = min_lot
        self.max_lot = max_lot
        self.sl_atr_mult = sl_atr_mult
        self.confidence_threshold = confidence_threshold
        self.max_bars_held = max_bars_held
        self.slippage_pts = slippage_pts
        self.sl_slippage_pts = sl_slippage_pts
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        close: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        atr: np.ndarray,
        probs: np.ndarray,
        hours_utc: np.ndarray,
    ) -> BacktestResult:
        """Run backtest over all bars.

        Args:
            close, high, low: price arrays, shape (n_bars,)
            atr:              ATR(14) values, shape (n_bars,)
            probs:            LSTM probs [p_flat, p_up, p_down], shape (n_bars, 3)
            hours_utc:        hour of day 0-23 UTC, shape (n_bars,)

        Returns:
            BacktestResult with trades list, equity_curve, n_bars, and metrics.
        """
        n = len(close)
        equity = self.initial_equity
        equity_curve = np.empty(n + 1, dtype=np.float64)
        equity_curve[0] = equity
        trades: list[Trade] = []
        open_trade: Trade | None = None

        for i in range(n):
            c = float(close[i])
            h = float(high[i])
            lo = float(low[i])
            a = float(atr[i]) if not np.isnan(atr[i]) else 0.0
            p = probs[i]      # [p_flat, p_up, p_down]
            hour = int(hours_utc[i])

            # --- Manage open trade (trailing stop, SL, time stop) ---
            if open_trade is not None:
                t = open_trade
                bars_held = i - t.entry_bar

                # Update trailing stop based on unrealized profit vs ATR
                if a > 0:
                    unrealized = (c - t.entry_price) * t.direction
                    if unrealized >= 3.0 * a:
                        new_sl = c - t.direction * 1.5 * a
                        if t.direction == 1:
                            t.sl_price = max(t.sl_price, new_sl)
                        else:
                            t.sl_price = min(t.sl_price, new_sl)
                    elif unrealized >= 2.0 * a:
                        new_sl = c - t.direction * 1.0 * a
                        if t.direction == 1:
                            t.sl_price = max(t.sl_price, new_sl)
                        else:
                            t.sl_price = min(t.sl_price, new_sl)
                    elif unrealized >= 1.0 * a:
                        # Move SL to breakeven
                        if t.direction == 1:
                            t.sl_price = max(t.sl_price, t.entry_price)
                        else:
                            t.sl_price = min(t.sl_price, t.entry_price)

                # Check SL
                sl_hit = (t.direction == 1 and lo <= t.sl_price) or (
                    t.direction == -1 and h >= t.sl_price
                )
                if sl_hit:
                    exit_px = t.sl_price - t.direction * self.sl_slippage_pts
                    equity = self._close_trade(t, exit_px, i, "sl", equity)
                    trades.append(t)
                    open_trade = None
                elif bars_held >= self.max_bars_held:
                    exit_px = c - t.direction * self.slippage_pts
                    equity = self._close_trade(t, exit_px, i, "time", equity)
                    trades.append(t)
                    open_trade = None

            # --- Open new trade if no position open ---
            if open_trade is None and a > 0:
                action = self._get_action(p)
                if action != 0:
                    spread = _SPREAD_BY_HOUR.get(hour, 30.0)
                    entry_px = c + action * (spread / 2.0 + self.slippage_pts)
                    lot = self._compute_lot_size(equity, a)
                    sl_px = entry_px - action * self.sl_atr_mult * a
                    commission = self.commission_per_lot * lot
                    open_trade = Trade(
                        direction=action,
                        entry_bar=i,
                        entry_price=entry_px,
                        sl_price=sl_px,
                        lot_size=lot,
                        entry_equity=equity,
                        commission=commission,
                    )

            equity_curve[i + 1] = equity

        # Close remaining open trade at end of data
        if open_trade is not None:
            exit_px = float(close[-1]) - open_trade.direction * self.slippage_pts
            equity = self._close_trade(open_trade, exit_px, n - 1, "close_all", equity)
            trades.append(open_trade)
            equity_curve[n] = equity

        metrics = compute_metrics(trades, equity_curve)
        log.info(
            f"Backtest: {metrics['total_trades']} trades | "
            f"return={metrics['total_return_pct']:.2f}% | "
            f"sharpe={metrics['sharpe_ratio']:.2f} | "
            f"max_dd={metrics['max_drawdown_pct']:.2f}%"
        )
        return BacktestResult(
            trades=trades,
            equity_curve=equity_curve,
            n_bars=n,
            metrics=metrics,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_action(self, probs: np.ndarray) -> int:
        """Return 1 (BUY), -1 (SELL), or 0 (HOLD).

        probs layout: [p_flat, p_up, p_down]
        """
        p_up = float(probs[1])
        p_down = float(probs[2])
        if p_up > p_down and p_up > self.confidence_threshold:
            return 1
        if p_down > p_up and p_down > self.confidence_threshold:
            return -1
        return 0

    def _compute_lot_size(self, equity: float, atr: float) -> float:
        """Risk-based sizing: lot = (equity * base_risk_pct) / (sl_distance * point_value)."""
        risk_amount = equity * self.base_risk_pct
        sl_distance = self.sl_atr_mult * atr
        if sl_distance <= 0:
            return self.min_lot
        lot = risk_amount / (sl_distance * self.point_value_per_lot)
        return float(np.clip(round(lot, 2), self.min_lot, self.max_lot))

    def _close_trade(
        self,
        trade: Trade,
        exit_price: float,
        exit_bar: int,
        reason: str,
        equity: float,
    ) -> float:
        """Fill Trade exit fields and return updated equity."""
        trade.exit_bar = exit_bar
        trade.exit_price = exit_price
        trade.gross_pnl = (
            (exit_price - trade.entry_price)
            * trade.direction
            * trade.lot_size
            * self.point_value_per_lot
        )
        trade.net_pnl = trade.gross_pnl - trade.commission
        if trade.entry_equity > 0:
            trade.net_pnl_pct = trade.net_pnl / trade.entry_equity
        else:
            trade.net_pnl_pct = 0.0
        trade.exit_reason = reason
        trade.is_open = False
        return equity + trade.net_pnl
```

- [ ] **Step 8: Run tests to verify they pass**

```
pytest tests/test_backtester.py -v
```

Expected: 5 PASSED

- [ ] **Step 9: Lint**

```
ruff check src/backtest/ --fix
```

Expected: no errors (or only auto-fixed)

- [ ] **Step 10: Commit**

```
git add src/backtest/__init__.py src/backtest/trade.py src/backtest/backtester.py src/backtest/metrics.py tests/test_backtester.py pyproject.toml
git commit -m "feat(phase4): add Trade dataclass + Backtester core (stub metrics)"
```

---

## Task 2: Backtest Metrics

**Files:**
- Modify: `src/backtest/metrics.py` (replace stub with full implementation)
- Test: `tests/test_backtest_metrics.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_backtest_metrics.py`:

```python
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
    """No trades -> all zero/zero metrics, n_bars correct."""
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
```

- [ ] **Step 2: Run tests to verify they fail**

```
pytest tests/test_backtest_metrics.py -v
```

Expected: 4 of 5 tests FAIL (stub returns zeros for most fields)

- [ ] **Step 3: Replace stub with full `src/backtest/metrics.py`**

```python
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
    gross_wins = sum(t.net_pnl for t in wins)
    gross_losses = abs(sum(t.net_pnl for t in losses))

    win_rate = len(wins) / len(trades)
    if gross_losses > 0:
        profit_factor = gross_wins / gross_losses
    elif gross_wins > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    initial_equity = float(equity_curve[0])
    final_equity = float(equity_curve[-1])
    total_return_pct = (final_equity - initial_equity) / initial_equity * 100.0

    years = n_bars / bars_per_year if n_bars > 0 else 1.0
    if initial_equity > 0 and years > 0:
        annual_return_pct = ((final_equity / initial_equity) ** (1.0 / years) - 1.0) * 100.0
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
```

- [ ] **Step 4: Run tests to verify they pass**

```
pytest tests/test_backtest_metrics.py tests/test_backtester.py -v
```

Expected: 10 PASSED (5 + 5)

- [ ] **Step 5: Lint**

```
ruff check src/backtest/metrics.py --fix
```

- [ ] **Step 6: Commit**

```
git add src/backtest/metrics.py tests/test_backtest_metrics.py
git commit -m "feat(phase4): add compute_metrics() with full performance statistics"
```

---

## Task 3: Gymnasium TradingEnv

**Files:**
- Create: `src/envs/__init__.py`
- Create: `src/envs/trading_env.py`
- Test: `tests/test_trading_env.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_trading_env.py`:

```python
"""Tests for TradingEnv: obs shape, action effects, episode termination."""
from __future__ import annotations

import numpy as np
import pytest

from src.envs.trading_env import BUY_FULL, CLOSE_ALL, HOLD, SELL_FULL, TradingEnv


def _make_env(n: int = 100, initial_equity: float = 10_000.0) -> TradingEnv:
    rng = np.random.default_rng(0)
    close = np.linspace(2000.0, 2100.0, n)
    high = close + 5.0
    low = close - 5.0
    atr = np.full(n, 15.0)
    hours_utc = np.full(n, 10)
    features = rng.standard_normal((n, 48)).astype(np.float32)
    # Regime: trending=1, ranging=0, volatile=0
    features[:, 42] = 1.0
    features[:, 43] = 0.0
    features[:, 44] = 0.0
    probs = np.column_stack([
        np.full(n, 0.10),   # p_flat
        np.full(n, 0.80),   # p_up
        np.full(n, 0.10),   # p_down
    ]).astype(np.float32)
    return TradingEnv(
        features=features,
        probs=probs,
        close=close,
        high=high,
        low=low,
        atr=atr,
        hours_utc=hours_utc,
        initial_equity=initial_equity,
        base_risk_pct=0.003,
        min_lot=0.01,
        max_lot=1.0,
    )


def test_reset_obs_shape_and_dtype():
    """reset() returns float32 obs of shape (21,)."""
    env = _make_env()
    obs, info = env.reset()
    assert obs.shape == (21,)
    assert obs.dtype == np.float32


def test_hold_action_no_trade_opened():
    """HOLD (action=0) on step 0 does not open a position."""
    env = _make_env()
    env.reset()
    _, _, _, _, info = env.step(HOLD)
    assert env._open_trade is None
    assert info["n_trades"] == 0


def test_buy_full_opens_long_position():
    """BUY_FULL (action=2) opens a trade with direction=1."""
    env = _make_env()
    env.reset()
    env.step(BUY_FULL)
    assert env._open_trade is not None
    assert env._open_trade.direction == 1
    assert env._open_trade.lot_size >= 0.01


def test_close_all_closes_open_position():
    """CLOSE_ALL after BUY_FULL closes the trade and adds it to closed_trades."""
    env = _make_env()
    env.reset()
    env.step(BUY_FULL)
    assert env._open_trade is not None
    env.step(CLOSE_ALL)
    assert env._open_trade is None
    assert len(env._closed_trades) == 1
    assert env._closed_trades[0].exit_reason == "close_all"


def test_episode_terminates_at_last_bar():
    """Stepping n times returns terminated=True on the last step."""
    n = 20
    env = _make_env(n=n)
    env.reset()
    terminated = False
    for _ in range(n):
        _, _, terminated, _, _ = env.step(HOLD)
    assert terminated
```

- [ ] **Step 2: Run tests to verify they fail**

```
pytest tests/test_trading_env.py -v
```

Expected: 5 ERRORS (ImportError)

- [ ] **Step 3: Create `src/envs/__init__.py`**

```python
"""Gymnasium-compatible trading environments."""
```

- [ ] **Step 4: Create `src/envs/trading_env.py`**

```python
"""Gymnasium trading environment for XAU/USD with pre-computed LSTM signals.

Observation space (21,):
  [0:4]   LSTM signal: [p_flat, p_up, p_down, confidence]
           confidence = max(p) - second_highest(p)
  [4:14]  10 market features from MARKET_FEATURE_INDICES
  [14:18] Account: [equity_ratio, floating_pnl_pct, n_positions, hours_held]
  [18:21] Regime: [regime_trending, regime_ranging, regime_volatile]

Action space Discrete(6):
  0 = HOLD
  1 = BUY_HALF   (0.5x base lot)
  2 = BUY_FULL   (1.0x base lot)
  3 = SELL_HALF  (0.5x base lot)
  4 = SELL_FULL  (1.0x base lot)
  5 = CLOSE_ALL

Reward per step:
  realized_pnl_pct - transaction_cost_pct - dd_penalty
  dd_penalty = 0.01 if drawdown > dd_penalty_threshold (default 3%)
"""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.backtest.trade import Trade
from src.utils.logging import get_logger

log = get_logger(__name__)

# Selected feature indices from the 48-feature array
# atr_14_norm=18, adx_14=14, rsi_14=24, macd_hist=25, bb_pct=20,
# ema8_dist=8, ema50_slope=17, h1_adx=33, h4_trend=36, htf_alignment=37
MARKET_FEATURE_INDICES: list[int] = [18, 14, 24, 25, 20, 8, 17, 33, 36, 37]

# HMM regime one-hot indices (regime_trending, regime_ranging, regime_volatile)
REGIME_INDICES: list[int] = [42, 43, 44]

# Action constants
HOLD = 0
BUY_HALF = 1
BUY_FULL = 2
SELL_HALF = 3
SELL_FULL = 4
CLOSE_ALL = 5

# Lot multiplier per action
_LOT_MULT: dict[int, float] = {
    BUY_HALF: 0.5,
    BUY_FULL: 1.0,
    SELL_HALF: 0.5,
    SELL_FULL: 1.0,
}


class TradingEnv(gym.Env):
    """Gymnasium environment backed by pre-computed LSTM probabilities.

    Args:
        features:              scaled feature array, shape (n_bars, 48)
        probs:                 LSTM probs [p_flat, p_up, p_down], shape (n_bars, 3)
        close, high, low:      price arrays, shape (n_bars,)
        atr:                   ATR(14) values, shape (n_bars,)
        hours_utc:             hour of day 0-23 UTC, shape (n_bars,)
        initial_equity:        starting equity in USD
        base_risk_pct:         base risk fraction per trade
        point_value_per_lot:   USD per $1 price move per lot (100 for XAU)
        commission_per_lot:    USD commission per lot round-turn
        min_lot:               minimum lot size
        max_lot:               maximum lot size
        sl_atr_mult:           SL = entry +/- sl_atr_mult * ATR
        max_bars_held:         time stop (bars)
        slippage_pts:          fixed entry slippage in price points
        sl_slippage_pts:       extra slippage when SL is hit
        dd_penalty_threshold:  drawdown fraction above which penalty applies
    """

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(
        self,
        features: np.ndarray,
        probs: np.ndarray,
        close: np.ndarray,
        high: np.ndarray,
        low: np.ndarray,
        atr: np.ndarray,
        hours_utc: np.ndarray,
        initial_equity: float = 10_000.0,
        base_risk_pct: float = 0.003,
        point_value_per_lot: float = 100.0,
        commission_per_lot: float = 7.0,
        min_lot: float = 0.01,
        max_lot: float = 1.0,
        sl_atr_mult: float = 1.5,
        max_bars_held: int = 12,
        slippage_pts: float = 1.5,
        sl_slippage_pts: float = 2.0,
        dd_penalty_threshold: float = 0.03,
    ) -> None:
        super().__init__()

        self._features = features.astype(np.float32)
        self._probs = probs.astype(np.float32)
        self._close = close.astype(np.float64)
        self._high = high.astype(np.float64)
        self._low = low.astype(np.float64)
        self._atr = atr.astype(np.float64)
        self._hours_utc = hours_utc.astype(np.int32)
        self._n_bars = len(close)

        self.initial_equity = initial_equity
        self.base_risk_pct = base_risk_pct
        self.point_value_per_lot = point_value_per_lot
        self.commission_per_lot = commission_per_lot
        self.min_lot = min_lot
        self.max_lot = max_lot
        self.sl_atr_mult = sl_atr_mult
        self.max_bars_held = max_bars_held
        self.slippage_pts = slippage_pts
        self.sl_slippage_pts = sl_slippage_pts
        self.dd_penalty_threshold = dd_penalty_threshold

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(21,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(6)

        # Episode state (reset in reset())
        self._bar: int = 0
        self._equity: float = initial_equity
        self._peak_equity: float = initial_equity
        self._open_trade: Trade | None = None
        self._closed_trades: list[Trade] = []

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self._bar = 0
        self._equity = self.initial_equity
        self._peak_equity = self.initial_equity
        self._open_trade = None
        self._closed_trades = []
        return self._get_obs(), {}

    def step(
        self,
        action: int,
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert 0 <= action <= 5, f"Invalid action {action}"

        reward = 0.0
        c = float(self._close[self._bar])
        h = float(self._high[self._bar])
        lo = float(self._low[self._bar])
        a = float(self._atr[self._bar]) if not np.isnan(self._atr[self._bar]) else 0.0

        # --- Manage open trade: trailing stop, SL check, time stop ---
        if self._open_trade is not None:
            t = self._open_trade
            bars_held = self._bar - t.entry_bar

            if a > 0:
                unrealized = (c - t.entry_price) * t.direction
                if unrealized >= 3.0 * a:
                    new_sl = c - t.direction * 1.5 * a
                    if t.direction == 1:
                        t.sl_price = max(t.sl_price, new_sl)
                    else:
                        t.sl_price = min(t.sl_price, new_sl)
                elif unrealized >= 2.0 * a:
                    new_sl = c - t.direction * 1.0 * a
                    if t.direction == 1:
                        t.sl_price = max(t.sl_price, new_sl)
                    else:
                        t.sl_price = min(t.sl_price, new_sl)
                elif unrealized >= 1.0 * a:
                    if t.direction == 1:
                        t.sl_price = max(t.sl_price, t.entry_price)
                    else:
                        t.sl_price = min(t.sl_price, t.entry_price)

            sl_hit = (t.direction == 1 and lo <= t.sl_price) or (
                t.direction == -1 and h >= t.sl_price
            )
            if sl_hit:
                exit_px = t.sl_price - t.direction * self.sl_slippage_pts
                reward += self._close_trade(t, exit_px, self._bar, "sl")
            elif bars_held >= self.max_bars_held:
                exit_px = c - t.direction * self.slippage_pts
                reward += self._close_trade(t, exit_px, self._bar, "time")

        # --- Process agent action ---
        if action == CLOSE_ALL:
            if self._open_trade is not None and self._open_trade.is_open:
                t = self._open_trade
                exit_px = c - t.direction * self.slippage_pts
                reward += self._close_trade(t, exit_px, self._bar, "close_all")

        elif action in (BUY_HALF, BUY_FULL):
            if self._open_trade is None and a > 0:
                reward += self._open_trade_action(1, c, a, _LOT_MULT[action])

        elif action in (SELL_HALF, SELL_FULL):
            if self._open_trade is None and a > 0:
                reward += self._open_trade_action(-1, c, a, _LOT_MULT[action])

        # Drawdown penalty
        if self._peak_equity > 0:
            dd = (self._peak_equity - self._equity) / self._peak_equity
            if dd > self.dd_penalty_threshold:
                reward -= 0.01

        self._bar += 1
        terminated = self._bar >= self._n_bars

        # Force-close at episode end
        if terminated and self._open_trade is not None and self._open_trade.is_open:
            t = self._open_trade
            exit_px = float(self._close[-1]) - t.direction * self.slippage_pts
            reward += self._close_trade(t, exit_px, self._n_bars - 1, "close_all")

        obs = self._get_obs() if not terminated else np.zeros(21, dtype=np.float32)
        info = {
            "equity": self._equity,
            "n_trades": len(self._closed_trades),
            "bar": self._bar,
        }
        return obs, float(reward), terminated, False, info

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_obs(self) -> np.ndarray:
        """Build the 21-dimensional observation vector."""
        bar = min(self._bar, self._n_bars - 1)
        p = self._probs[bar]  # [p_flat, p_up, p_down]

        # confidence = gap between highest and second-highest probability
        sorted_p = np.partition(p, -2)
        confidence = float(sorted_p[-1]) - float(sorted_p[-2])
        lstm_signal = np.array([p[0], p[1], p[2], confidence], dtype=np.float32)

        market = self._features[bar][MARKET_FEATURE_INDICES].astype(np.float32)

        equity_ratio = float(self._equity / self.initial_equity) - 1.0
        floating_pnl_pct = 0.0
        n_positions = 0.0
        hours_held = 0.0
        if self._open_trade is not None and self._open_trade.is_open:
            t = self._open_trade
            c = float(self._close[bar])
            fp = (c - t.entry_price) * t.direction * t.lot_size * self.point_value_per_lot
            floating_pnl_pct = fp / t.entry_equity if t.entry_equity > 0 else 0.0
            n_positions = 1.0
            hours_held = float((self._bar - t.entry_bar) * 0.25)  # M15 = 0.25 hr

        account = np.array(
            [equity_ratio, floating_pnl_pct, n_positions, hours_held],
            dtype=np.float32,
        )

        regime = self._features[bar][REGIME_INDICES].astype(np.float32)

        return np.concatenate([lstm_signal, market, account, regime])

    def _open_trade_action(
        self, direction: int, close_price: float, atr: float, lot_mult: float
    ) -> float:
        """Open a new trade. Returns negative transaction_cost_pct as reward."""
        lot = self._compute_lot_size(atr) * lot_mult
        lot = float(np.clip(round(lot, 2), self.min_lot, self.max_lot))
        entry_px = close_price + direction * self.slippage_pts
        sl_px = entry_px - direction * self.sl_atr_mult * atr
        commission = self.commission_per_lot * lot
        self._open_trade = Trade(
            direction=direction,
            entry_bar=self._bar,
            entry_price=entry_px,
            sl_price=sl_px,
            lot_size=lot,
            entry_equity=self._equity,
            commission=commission,
        )
        tc = commission / self._equity if self._equity > 0 else 0.0
        return -tc

    def _close_trade(
        self, trade: Trade, exit_price: float, exit_bar: int, reason: str
    ) -> float:
        """Close trade. Returns realized_pnl_pct - transaction_cost_pct."""
        trade.exit_bar = exit_bar
        trade.exit_price = exit_price
        trade.gross_pnl = (
            (exit_price - trade.entry_price)
            * trade.direction
            * trade.lot_size
            * self.point_value_per_lot
        )
        trade.net_pnl = trade.gross_pnl - trade.commission
        if trade.entry_equity > 0:
            trade.net_pnl_pct = trade.net_pnl / trade.entry_equity
        else:
            trade.net_pnl_pct = 0.0
        trade.exit_reason = reason
        trade.is_open = False

        self._equity += trade.net_pnl
        self._peak_equity = max(self._peak_equity, self._equity)
        self._closed_trades.append(trade)
        self._open_trade = None

        tc = trade.commission / trade.entry_equity if trade.entry_equity > 0 else 0.0
        return trade.net_pnl_pct - tc

    def _compute_lot_size(self, atr: float) -> float:
        """risk_amount / (sl_distance * point_value_per_lot)."""
        risk_amount = self._equity * self.base_risk_pct
        sl_distance = self.sl_atr_mult * atr
        if sl_distance <= 0:
            return self.min_lot
        lot = risk_amount / (sl_distance * self.point_value_per_lot)
        return float(np.clip(round(lot, 2), self.min_lot, self.max_lot))
```

- [ ] **Step 5: Run tests to verify they pass**

```
pytest tests/test_trading_env.py -v
```

Expected: 5 PASSED

- [ ] **Step 6: Run all Phase 4 tests together**

```
pytest tests/test_backtester.py tests/test_backtest_metrics.py tests/test_trading_env.py -v
```

Expected: 15 PASSED

- [ ] **Step 7: Lint**

```
ruff check src/envs/ --fix
```

- [ ] **Step 8: Commit**

```
git add src/envs/__init__.py src/envs/trading_env.py tests/test_trading_env.py
git commit -m "feat(phase4): add TradingEnv (Gymnasium) with 21-dim obs and 6-action space"
```

---

## Task 4: CLI run_backtest.py + Tag

**Files:**
- Create: `scripts/run_backtest.py`

This script loads the champion LSTM, runs inference over a date split, then runs the Backtester and prints a formatted report.

- [ ] **Step 1: Create `scripts/run_backtest.py`**

```python
"""Run a backtest using the champion LSTM model on historical data.

Usage:
    python scripts/run_backtest.py
    python scripts/run_backtest.py --split val
    python scripts/run_backtest.py --parquet data/processed/XAUUSDm_features.parquet

Output:
    Console report + JSON saved to data/backtest_<split>_results.json
"""
from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np
import pandas as pd
import torch

from src.models.model_registry import ModelRegistry
from src.backtest.backtester import Backtester
from src.utils.logging import get_logger, setup_logging

log = get_logger(__name__)

# Feature columns layout (must match build_features.py)
_REGIME_COLS = ["regime_trending", "regime_ranging", "regime_volatile", "regime_confidence"]
_ACCOUNT_COLS = ["account_equity_ratio", "account_floating_pnl"]


def _compute_probs(
    model: torch.nn.Module,
    scaler: object,
    feature_array: np.ndarray,
    seq_len: int = 60,
    batch_size: int = 512,
) -> np.ndarray:
    """Run LSTM inference over all bars. Returns probs array shape (n, 3).

    Bars with fewer than seq_len history get uniform probs [1/3, 1/3, 1/3].
    """
    from src.features.feature_engine import FEATURE_NAMES
    n = len(feature_array)
    probs = np.full((n, 3), 1.0 / 3.0, dtype=np.float32)

    scaled = scaler.transform(feature_array)

    windows = []
    indices = []
    for i in range(seq_len - 1, n):
        windows.append(scaled[i - seq_len + 1: i + 1])
        indices.append(i)

    if not windows:
        log.warning("Not enough bars for inference (need >= seq_len=%d)", seq_len)
        return probs

    x = torch.tensor(np.stack(windows), dtype=torch.float32)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = x[start: start + batch_size]
            logits = model(batch)
            batch_probs = torch.softmax(logits, dim=1).numpy()
            for j, idx in enumerate(indices[start: start + batch_size]):
                probs[idx] = batch_probs[j]

    log.info(f"LSTM inference complete: {len(windows)} windows over {n} bars")
    return probs


@click.command()
@click.option(
    "--parquet",
    default="data/processed/XAUUSDm_features.parquet",
    show_default=True,
    type=click.Path(exists=True),
    help="Features parquet file",
)
@click.option(
    "--split-info",
    default="data/processed/split_info.json",
    show_default=True,
    type=click.Path(exists=True),
    help="Split boundaries JSON from build_features.py",
)
@click.option(
    "--registry-dir",
    default="data/models/registry",
    show_default=True,
    type=click.Path(),
    help="Model registry directory",
)
@click.option(
    "--split",
    default="test",
    type=click.Choice(["train", "val", "test"]),
    show_default=True,
    help="Which data split to backtest",
)
@click.option(
    "--output-dir",
    default="data",
    show_default=True,
    type=click.Path(),
    help="Directory to save results JSON",
)
@click.option(
    "--initial-equity",
    default=10_000.0,
    show_default=True,
    type=float,
    help="Starting equity in USD",
)
@click.option(
    "--confidence",
    default=0.25,
    show_default=True,
    type=float,
    help="Minimum directional probability to open a trade",
)
def cli(
    parquet: str,
    split_info: str,
    registry_dir: str,
    split: str,
    output_dir: str,
    initial_equity: float,
    confidence: float,
) -> None:
    """Run backtest with champion LSTM model and print performance report."""
    setup_logging()

    # 1. Load champion model
    log.info("Loading champion model...")
    registry = ModelRegistry(registry_dir)
    model, scaler, metadata = registry.load_champion()
    log.info(
        f"Champion: {metadata['version']} | "
        f"val_f1_macro={metadata['metrics'].get('val_f1_macro', 0):.4f}"
    )

    # 2. Load parquet
    log.info(f"Loading features from {parquet}...")
    df = pd.read_parquet(parquet)

    # 3. Determine split boundaries
    with open(split_info) as f:
        info = json.load(f)
    train_end = int(info["train_end_idx"])
    val_end = int(info["val_end_idx"])
    n_total = len(df)

    if split == "train":
        start_idx, end_idx = 0, train_end
    elif split == "val":
        start_idx, end_idx = train_end, val_end
    else:  # test
        start_idx, end_idx = val_end, n_total

    log.info(f"Split '{split}': rows {start_idx}..{end_idx} ({end_idx - start_idx} bars)")
    df_split = df.iloc[start_idx:end_idx].reset_index(drop=True)

    # 4. Extract feature array (48 cols)
    from src.features.feature_engine import FEATURE_NAMES
    feat_cols = FEATURE_NAMES + _REGIME_COLS + _ACCOUNT_COLS
    feature_array = df_split[feat_cols].to_numpy(dtype=np.float64)

    # 5. Run LSTM inference
    probs = _compute_probs(model, scaler, feature_array)

    # 6. Extract raw OHLCV + time
    close = df_split["close"].to_numpy(dtype=np.float64)
    high = df_split["high"].to_numpy(dtype=np.float64)
    low = df_split["low"].to_numpy(dtype=np.float64)
    # ATR: use atr_14_norm * close as approximate ATR (feature index 18 is normalized)
    # Prefer 'atr_14' column if available, else fall back to atr_14_norm * close
    if "atr_14" in df_split.columns:
        atr = df_split["atr_14"].to_numpy(dtype=np.float64)
    else:
        atr_norm = df_split["atr_14_norm"].to_numpy(dtype=np.float64)
        atr = atr_norm * close

    # Hours UTC from timestamp
    timestamps = pd.to_datetime(df_split["timestamp"])
    hours_utc = timestamps.dt.hour.to_numpy(dtype=np.int32)

    # 7. Run backtest
    log.info("Running backtest...")
    bt = Backtester(
        initial_equity=initial_equity,
        confidence_threshold=confidence,
    )
    result = bt.run(close, high, low, atr, probs, hours_utc)
    m = result.metrics

    # 8. Print report
    print("\n" + "=" * 60)
    print(f"BACKTEST REPORT  |  Split: {split.upper()}  |  Bars: {result.n_bars}")
    print("=" * 60)
    print(f"  Total trades:      {m['total_trades']}")
    print(f"  Win rate:          {m['win_rate'] * 100:.1f}%")
    print(f"  Profit factor:     {m['profit_factor']:.2f}")
    print(f"  Total return:      {m['total_return_pct']:.2f}%")
    print(f"  Annual return:     {m['annual_return_pct']:.2f}%")
    print(f"  Sharpe ratio:      {m['sharpe_ratio']:.2f}")
    print(f"  Sortino ratio:     {m['sortino_ratio']:.2f}")
    print(f"  Max drawdown:      {m['max_drawdown_pct']:.2f}%")
    print(f"  Calmar ratio:      {m['calmar_ratio']:.2f}")
    print(f"  Avg PnL/trade:     {m['avg_pnl_pct']:.4f}%")
    print(f"  Avg hold bars:     {m['avg_hold_bars']:.1f}")
    print("=" * 60)

    # Exit reasons breakdown
    if result.trades:
        reasons: dict[str, int] = {}
        for t in result.trades:
            reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
        print("  Exit reasons:")
        for reason, count in sorted(reasons.items()):
            pct = count / len(result.trades) * 100
            print(f"    {reason:12s}: {count:4d} ({pct:.1f}%)")
        print("=" * 60)

    # 9. Save JSON results
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"backtest_{split}_results.json"
    save_data = {
        "split": split,
        "model_version": metadata["version"],
        "n_bars": result.n_bars,
        "metrics": {
            k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
            for k, v in m.items()
        },
        "equity_curve": result.equity_curve.tolist(),
    }
    out_path.write_text(json.dumps(save_data, indent=2))
    log.info(f"Results saved to {out_path}")


if __name__ == "__main__":
    cli()
```

- [ ] **Step 2: Smoke-test the CLI (dry import check)**

```
python -c "from scripts.run_backtest import cli; print('import OK')"
```

Expected output: `import OK`

- [ ] **Step 3: Run full test suite**

```
pytest tests/test_backtester.py tests/test_backtest_metrics.py tests/test_trading_env.py -v
```

Expected: 15 PASSED

- [ ] **Step 4: Lint all Phase 4 files**

```
ruff check src/backtest/ src/envs/ scripts/run_backtest.py --fix
```

Expected: no errors

- [ ] **Step 5: Commit and tag**

```
git add scripts/run_backtest.py
git commit -m "feat(phase4): add run_backtest.py CLI -- loads champion LSTM, runs realistic backtest"
git tag phase4-complete
```

- [ ] **Step 6: Verify the tag**

```
git tag --list | findstr phase4
```

Expected: `phase4-complete`

---

## Self-Review

### Spec coverage check

| Spec requirement (§7, §8, §5) | Covered by |
|-------------------------------|------------|
| Variable spread by session (§8) | `Backtester._SPREAD_BY_HOUR` |
| Entry/exit slippage (§8) | `slippage_pts`, `sl_slippage_pts` in `Backtester` |
| Commission $7/lot round-turn (§8) | `commission_per_lot` param + applied in `_close_trade` |
| Trailing stop 1x/2x/3x ATR (§6.3) | Trailing logic in `Backtester.run()` and `TradingEnv.step()` |
| Time stop 12 bars M15 (§6.3) | `max_bars_held=12` default |
| Risk-based position sizing (§6.2) | `_compute_lot_size()` |
| Observation space dim=21 (§5.1) | `TradingEnv._get_obs()` |
| Action space Discrete(6) (§5.1) | `TradingEnv.action_space` |
| Reward = pnl - cost - dd_penalty (§5.2) | `TradingEnv.step()` |
| Sharpe, Sortino, Calmar, max_dd (§8) | `compute_metrics()` |
| Champion LSTM used for signals | `run_backtest.py` loads `ModelRegistry.load_champion()` |

### No placeholders found

All steps contain complete, runnable code. No TBD, TODO, or similar.

### Type consistency check

- `Trade` fields used in `Backtester._close_trade()` match `trade.py` definition.
- `BacktestResult.total_trades` property reads from `metrics["total_trades"]` which `compute_metrics()` always sets.
- `TradingEnv._close_trade()` sets same `Trade` fields as `Backtester._close_trade()`.
- `MARKET_FEATURE_INDICES` and `REGIME_INDICES` are consistent between `trading_env.py` doc-comments and actual values.
