# Phase 6: Risk Manager + ZeroMQ Server + MQL5 EA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the live-trading bridge: a RiskManager safety layer, a Python ZeroMQ REP server that runs LSTM+PPO inference on each M15 bar, and a MQL5 EA client that connects to the server and executes trade commands.

**Architecture:** MT5 EA detects each M15 bar close and sends OHLCV+account JSON to the Python ZeroMQ server (REQ/REP). The server's Orchestrator runs FeatureEngine -> LSTM -> PPO -> RiskManager and replies with a trade command (BUY/SELL/CLOSE/HOLD). The MQL5 EA executes the command and manages trailing stops using the same logic as the Backtester.

**Tech Stack:** pyzmq>=25.0, Stable-Baselines3, PyTorch, pandas-ta, hmmlearn, click; MQL5 with mql5-zmq library (dingmaotu/mql4-lib)

---

## File Structure

**New files:**
- `src/risk/__init__.py` — empty package marker
- `src/risk/risk_manager.py` — RiskManager: hard rules, dynamic lot sizing, circuit breaker
- `src/server/__init__.py` — empty package marker
- `src/server/orchestrator.py` — Orchestrator: M15 bar -> features -> LSTM -> PPO -> RiskManager -> command
- `src/server/zmq_server.py` — ZmqServer: REP socket loop around orchestrator
- `scripts/run_server.py` — CLI to start the server
- `mql5/TrendFollowingEA.mq5` — MQL5 EA client
- `tests/test_risk_manager.py`
- `tests/test_orchestrator.py`
- `tests/test_zmq_server.py`

**Modified:**
- `pyproject.toml` — add `pyzmq>=25.0`

---

## Constants and Protocols

**ZeroMQ request (EA -> Python):** JSON string with keys:
```
timestamp (ISO8601 str), open, high, low, close, volume, spread_pts, atr, hour_utc,
account_balance, account_equity,
pos_count (int 0/1), pos_direction (int 0/1/-1),
pos_open_price, pos_open_time (ISO8601 or ""), pos_profit,
is_news_blackout (bool)
```

**ZeroMQ reply (Python -> EA):** JSON string:
```
{"action": "HOLD"|"BUY"|"SELL"|"CLOSE", "lots": float, "sl_pts": float,
 "mode": "LIVE"|"PAPER", "reason": str}
```

**Feature array layout (48 columns, matches build_features.py):**
- indices 0-41: FEATURE_NAMES from FeatureEngine
- indices 42-45: regime_trending, regime_ranging, regime_volatile, regime_confidence
- indices 46-47: account_equity_ratio, account_floating_pnl

---

## Task 1: RiskManager

**Files:**
- Create: `src/risk/__init__.py`
- Create: `src/risk/risk_manager.py`
- Create: `tests/test_risk_manager.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_risk_manager.py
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
    rm._week_start_equity = 10_000.0
    equity_now = 10_000.0 * (1.0 - MAX_WEEKLY_LOSS_PCT)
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
```

- [ ] **Step 2: Run tests to verify they fail**

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -m pytest tests/test_risk_manager.py -v 2>&1 | Select-Object -First 30
```

Expected: ImportError for `src.risk.risk_manager`

- [ ] **Step 3: Create package markers**

```python
# src/risk/__init__.py
```

```python
# src/server/__init__.py
```

- [ ] **Step 4: Implement RiskManager**

```python
# src/risk/risk_manager.py
"""Risk Manager: hard rules, dynamic position sizing, circuit breaker.

Implements spec section 6 safety layer that overrides RL agent decisions.
All strings are ASCII only (Windows UnicodeEncodeError prevention).
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from typing import Literal

import numpy as np

from src.utils.logging import get_logger

log = get_logger(__name__)

# Hard thresholds (spec section 6.1)
MAX_DAILY_LOSS_PCT: float = 0.02       # -2% -> close all + pause until tomorrow
MAX_WEEKLY_LOSS_PCT: float = 0.04      # -4% -> pause until next week
MAX_DRAWDOWN_PCT: float = 0.05         # -5% -> hard stop
MAX_CONSECUTIVE_LOSSES: int = 5        # -> pause 4h, lot x0.5
CONSECUTIVE_LOSS_PAUSE_HOURS: float = 4.0
MAX_OPEN_POSITIONS: int = 3
MAX_PER_DIRECTION: int = 2
SPREAD_FILTER_PTS: float = 30.0       # XAU price points

# Circuit breaker thresholds (spec section 6.4)
CIRCUIT_BREAKER_WIN_RATE: float = 0.40  # rolling 50-trade win rate
CIRCUIT_BREAKER_DAILY_LOSS: float = 0.015  # -1.5% daily

# Position sizing (spec section 6.2)
BASE_RISK_PCT: float = 0.003           # 0.3% base risk per trade
MAX_RISK_PCT: float = 0.01             # hard cap at 1% per trade

_REGIME_MULT: dict[str, float] = {
    "trending": 1.2,
    "ranging": 0.6,
    "volatile": 0.8,
    "unknown": 0.4,
}


class RiskManager:
    """Safety layer enforcing hard limits and dynamic position sizing.

    State tracked:
        equity peak (for max drawdown), day/week start equity (for loss limits),
        consecutive losses (for pause + lot scaling), rolling 50-trade outcomes
        (for circuit breaker win rate), open position counts per direction,
        pause_until datetime, mode (LIVE or PAPER).

    Args:
        initial_equity:      starting equity in USD
        point_value_per_lot: USD per $1 price move per lot (100 for XAU)
        sl_atr_mult:         SL = sl_atr_mult * ATR (default 1.5)
        min_lot:             minimum lot size
        max_lot:             maximum lot size
    """

    def __init__(
        self,
        initial_equity: float,
        point_value_per_lot: float = 100.0,
        sl_atr_mult: float = 1.5,
        min_lot: float = 0.01,
        max_lot: float = 1.0,
    ) -> None:
        self.point_value_per_lot = point_value_per_lot
        self.sl_atr_mult = sl_atr_mult
        self.min_lot = min_lot
        self.max_lot = max_lot

        self._equity_peak: float = initial_equity
        self._day_start_equity: float = initial_equity
        self._week_start_equity: float = initial_equity
        self._consecutive_losses: int = 0
        self._recent_outcomes: deque[bool] = deque(maxlen=50)
        self._long_count: int = 0
        self._short_count: int = 0
        self._open_count: int = 0
        self._pause_until: datetime | None = None
        self.mode: Literal["LIVE", "PAPER"] = "LIVE"

    # ------------------------------------------------------------------
    # State update
    # ------------------------------------------------------------------

    def update_equity(
        self,
        equity: float,
        is_new_day: bool = False,
        is_new_week: bool = False,
    ) -> None:
        """Call once per M15 bar to update equity bookkeeping.

        Args:
            equity:      current account equity in USD
            is_new_day:  True if this bar is the first bar of a new UTC trading day
            is_new_week: True if this bar is the first bar of a new UTC week (Monday)
        """
        if equity > self._equity_peak:
            self._equity_peak = equity
        if is_new_day:
            self._day_start_equity = equity
        if is_new_week:
            self._week_start_equity = equity
        self._check_circuit_breaker(equity)

    def on_position_opened(self, direction: int) -> None:
        """Call immediately after a position is opened."""
        self._open_count += 1
        if direction == 1:
            self._long_count += 1
        elif direction == -1:
            self._short_count += 1

    def on_position_closed(
        self,
        direction: int,
        is_win: bool,
        now: datetime | None = None,
    ) -> None:
        """Call when a position is closed.

        Updates consecutive-loss counter and rolling win-rate buffer.
        Activates 4h pause if consecutive losses reach MAX_CONSECUTIVE_LOSSES.
        """
        now = now or datetime.now(timezone.utc)
        self._open_count = max(0, self._open_count - 1)
        if direction == 1:
            self._long_count = max(0, self._long_count - 1)
        elif direction == -1:
            self._short_count = max(0, self._short_count - 1)

        self._recent_outcomes.append(is_win)

        if is_win:
            self._consecutive_losses = 0
        else:
            self._consecutive_losses += 1
            if self._consecutive_losses >= MAX_CONSECUTIVE_LOSSES:
                self._pause_until = now + timedelta(hours=CONSECUTIVE_LOSS_PAUSE_HOURS)
                log.warning(
                    f"{MAX_CONSECUTIVE_LOSSES} consecutive losses: "
                    f"paused until {self._pause_until.isoformat()}"
                )

    # ------------------------------------------------------------------
    # Entry validation
    # ------------------------------------------------------------------

    def check_entry(
        self,
        direction: int,
        spread_pts: float,
        equity: float,
        is_news_blackout: bool = False,
        now: datetime | None = None,
    ) -> tuple[bool, str]:
        """Validate a proposed trade entry.

        Args:
            direction:       1=BUY, -1=SELL
            spread_pts:      current spread in price points
            equity:          current account equity in USD
            is_news_blackout: True when within +-15 min of high-impact news
            now:             current UTC datetime (defaults to system clock)

        Returns:
            (approved, reason) -- reason is empty string when approved
        """
        now = now or datetime.now(timezone.utc)

        if self._pause_until is not None and now < self._pause_until:
            return False, f"paused_until_{self._pause_until.isoformat()}"

        if spread_pts > SPREAD_FILTER_PTS:
            return False, f"spread_{spread_pts:.1f}_gt_{SPREAD_FILTER_PTS:.0f}pts"

        if is_news_blackout:
            return False, "news_blackout"

        if self._equity_peak > 0:
            dd = (self._equity_peak - equity) / self._equity_peak
            if dd >= MAX_DRAWDOWN_PCT:
                return False, f"max_drawdown_{dd:.1%}"

        if self._day_start_equity > 0:
            daily_loss = (self._day_start_equity - equity) / self._day_start_equity
            if daily_loss >= MAX_DAILY_LOSS_PCT:
                return False, f"daily_loss_{daily_loss:.1%}"

        if self._week_start_equity > 0:
            weekly_loss = (self._week_start_equity - equity) / self._week_start_equity
            if weekly_loss >= MAX_WEEKLY_LOSS_PCT:
                return False, f"weekly_loss_{weekly_loss:.1%}"

        if self._open_count >= MAX_OPEN_POSITIONS:
            return False, f"max_positions_{MAX_OPEN_POSITIONS}"

        if direction == 1 and self._long_count >= MAX_PER_DIRECTION:
            return False, f"max_long_{MAX_PER_DIRECTION}"
        if direction == -1 and self._short_count >= MAX_PER_DIRECTION:
            return False, f"max_short_{MAX_PER_DIRECTION}"

        return True, ""

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------

    def compute_lot(
        self,
        equity: float,
        atr: float,
        lstm_confidence: float,
        regime: str,
    ) -> float:
        """Dynamic position sizing per spec section 6.2.

        lot = (equity * adjusted_risk) / (sl_distance * point_value_per_lot)

        Args:
            equity:           current account equity in USD
            atr:              ATR(14) in price points
            lstm_confidence:  max(p) - second_max(p) in [0, 1]
            regime:           "trending"|"ranging"|"volatile"|"unknown"

        Returns:
            lot size clipped to [min_lot, max_lot]
        """
        risk = BASE_RISK_PCT

        # Confidence multiplier: 0 -> 0.5x, 1 -> 1.5x (linear)
        confidence_mult = 0.5 + float(np.clip(lstm_confidence, 0.0, 1.0))
        risk *= confidence_mult

        # Regime multiplier
        risk *= _REGIME_MULT.get(regime, 0.4)

        # Recent performance multiplier (need >=5 trades)
        if len(self._recent_outcomes) >= 5:
            win_rate = sum(self._recent_outcomes) / len(self._recent_outcomes)
            if win_rate > 0.60:
                risk *= 1.10   # +10% on win streak
            elif win_rate < 0.40:
                risk *= 0.80   # -20% on loss streak

        # Consecutive loss half-sizing (applied even if pause expired)
        if self._consecutive_losses >= MAX_CONSECUTIVE_LOSSES:
            risk *= 0.5

        # Drawdown throttle: linear reduction from 2% DD to 5% DD
        if self._equity_peak > 0:
            dd = (self._equity_peak - equity) / self._equity_peak
            if dd > 0.02:
                # at 2% DD: throttle=1.0; at 5% DD: throttle=0.0
                throttle = max(0.0, 1.0 - (dd - 0.02) / (MAX_DRAWDOWN_PCT - 0.02))
                risk *= throttle

        # Hard cap
        risk = min(risk, MAX_RISK_PCT)

        sl_distance = self.sl_atr_mult * atr
        if sl_distance <= 0:
            return self.min_lot

        lot = (equity * risk) / (sl_distance * self.point_value_per_lot)
        return float(np.clip(round(lot, 2), self.min_lot, self.max_lot))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_circuit_breaker(self, equity: float) -> None:
        """Flip to PAPER mode when circuit breaker conditions are met."""
        if self.mode == "PAPER":
            return

        # Condition 1: daily loss >= 1.5%
        if self._day_start_equity > 0:
            daily_loss = (self._day_start_equity - equity) / self._day_start_equity
            if daily_loss >= CIRCUIT_BREAKER_DAILY_LOSS:
                log.warning(
                    f"CIRCUIT BREAKER: daily_loss={daily_loss:.1%} >= "
                    f"{CIRCUIT_BREAKER_DAILY_LOSS:.1%} -> PAPER mode"
                )
                self.mode = "PAPER"
                return

        # Condition 2: rolling 50-trade win rate < 40% (need >=20 samples)
        if len(self._recent_outcomes) >= 20:
            win_rate = sum(self._recent_outcomes) / len(self._recent_outcomes)
            if win_rate < CIRCUIT_BREAKER_WIN_RATE:
                log.warning(
                    f"CIRCUIT BREAKER: rolling_win_rate={win_rate:.1%} < "
                    f"{CIRCUIT_BREAKER_WIN_RATE:.0%} -> PAPER mode"
                )
                self.mode = "PAPER"
```

- [ ] **Step 5: Run tests**

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -m pytest tests/test_risk_manager.py -v
```

Expected: 12 passed

- [ ] **Step 6: Commit**

```powershell
git add src/risk/__init__.py src/risk/risk_manager.py src/server/__init__.py tests/test_risk_manager.py
git commit -m @'
feat: add RiskManager with hard rules, position sizing, circuit breaker

- Hard rules: daily/weekly loss limits, max drawdown, consecutive losses,
  position count per direction, spread filter, news blackout
- Dynamic lot sizing: confidence mult, regime mult, performance mult, drawdown throttle
- Circuit breaker: PAPER mode on 1.5% daily loss or rolling win rate < 40%
- 12 tests covering all rule paths

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
'@
```

---

## Task 2: Orchestrator

**Files:**
- Create: `src/server/orchestrator.py`
- Create: `tests/test_orchestrator.py`

**Context:** The Orchestrator maintains a rolling buffer of raw M15 bar dicts. On each bar it builds a pandas DataFrame, resamples to H1/H4, calls FeatureEngine.compute(), adds HMM regime + account features to get 48 total, scales with the stored scaler, runs LSTM over the last seq_len rows, builds a TradingEnv-compatible 21-dim obs, calls PPO.predict(), validates with RiskManager, and returns a command dict. Uses model injection for testability; `from_registry_dirs()` factory loads real models.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_orchestrator.py
"""Tests for Orchestrator: warming up, buy action, hold, risk rejection.

All ASCII strings. No Unicode arrows or symbols.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import torch

from src.risk.risk_manager import RiskManager
from src.server.orchestrator import Orchestrator


# --- Mock helpers ---

class _MockLSTM(torch.nn.Module):
    """Returns zero logits -> softmax gives uniform [1/3, 1/3, 1/3]."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], 3)


class _MockPPO:
    """Always returns BUY_FULL (action=2)."""
    def predict(self, obs: np.ndarray, deterministic: bool = True):
        return np.array(2), None


class _MockPPOHold:
    """Always returns HOLD (action=0)."""
    def predict(self, obs: np.ndarray, deterministic: bool = True):
        return np.array(0), None


class _MockScaler:
    """Identity scaler: replaces NaN with 0 and returns float32."""
    def transform(self, x: np.ndarray) -> np.ndarray:
        return np.nan_to_num(x, nan=0.0).astype(np.float32)


def _make_orchestrator(ppo=None) -> Orchestrator:
    rm = RiskManager(initial_equity=10_000.0)
    return Orchestrator(
        lstm_model=_MockLSTM(),
        ppo_model=ppo or _MockPPO(),
        scaler=_MockScaler(),
        hmm_detector=None,
        risk_manager=rm,
        seq_len=60,
        buffer_size=500,
    )


def _make_bar(i: int, spread_pts: float = 20.0) -> dict:
    """Synthetic M15 bar starting 2026-01-02 00:00 UTC."""
    t = datetime(2026, 1, 2, 0, 0, tzinfo=timezone.utc) + timedelta(minutes=15 * i)
    close = 2000.0 + i * 0.1
    return {
        "timestamp": t.isoformat(),
        "open": close - 0.5, "high": close + 1.0,
        "low": close - 1.0, "close": close,
        "volume": 1000.0, "spread_pts": spread_pts, "atr": 15.0,
        "hour_utc": t.hour,
        "account_balance": 10_000.0, "account_equity": 10_000.0,
        "pos_count": 0, "pos_direction": 0,
        "pos_open_price": 0.0, "pos_open_time": "",
        "pos_profit": 0.0, "is_news_blackout": False,
    }


def test_warming_up_returns_hold():
    """First bar (< seq_len): Orchestrator returns HOLD with warming_up reason."""
    orch = _make_orchestrator()
    result = orch.process_bar(_make_bar(0))
    assert result["action"] == "HOLD"
    assert "warming_up" in result["reason"]


def test_buy_action_after_warmup():
    """After seq_len bars, PPO BUY_FULL -> BUY command with positive lots and sl_pts."""
    orch = _make_orchestrator(ppo=_MockPPO())
    result = None
    for i in range(80):  # 80 > seq_len=60
        result = orch.process_bar(_make_bar(i))
    assert result["action"] == "BUY"
    assert result["lots"] >= 0.01
    assert result["sl_pts"] > 0.0
    assert result["mode"] in ("LIVE", "PAPER")


def test_hold_action_from_ppo():
    """PPO HOLD (action=0) -> command action is HOLD with ppo_hold reason."""
    orch = _make_orchestrator(ppo=_MockPPOHold())
    result = None
    for i in range(80):
        result = orch.process_bar(_make_bar(i))
    assert result["action"] == "HOLD"
    assert result["reason"] == "ppo_hold"


def test_risk_rejection_wide_spread():
    """Spread > 30 pts: RiskManager rejects entry; HOLD returned with risk_ prefix."""
    orch = _make_orchestrator(ppo=_MockPPO())
    result = None
    for i in range(80):
        result = orch.process_bar(_make_bar(i, spread_pts=35.0))
    # PPO says BUY but risk rejects spread
    assert result["action"] == "HOLD"
    assert result["reason"].startswith("risk_")
```

- [ ] **Step 2: Run tests to verify they fail**

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -m pytest tests/test_orchestrator.py -v 2>&1 | Select-Object -First 20
```

Expected: ImportError for `src.server.orchestrator`

- [ ] **Step 3: Implement Orchestrator**

```python
# src/server/orchestrator.py
"""Orchestrator: M15 bar data -> features -> LSTM -> PPO -> RiskManager -> command.

Pipeline per M15 bar:
  1. Append bar to rolling buffer (buffer_size=500 bars)
  2. Resample M15 buffer to H1 and H4 DataFrames
  3. FeatureEngine.compute(m15, h1, h4) -> 42 features
  4. HMM regime features (4 cols): trending/ranging/volatile/confidence
  5. Account features (2 cols): equity_ratio, floating_pnl_pct
  6. Concatenate -> 48-feature array; replace NaN with 0
  7. Scale all rows with stored scaler
  8. Take last seq_len (60) scaled rows as LSTM window
  9. LSTM.forward(window) -> softmax -> probs [p_flat, p_up, p_down]
  10. Build 21-dim TradingEnv-compatible obs from probs + scaled features + account
  11. PPO.predict(obs, deterministic=True) -> action 0-5
  12. RiskManager.check_entry() -> approved/rejected
  13. RiskManager.compute_lot() -> lots
  14. Return command dict

Regime features note: for streaming inference the most recent H1 HMM state
is assigned to all M15 rows in the buffer. This is a deliberate simplification
(vs. per-bar merge_asof used during training) acceptable for a 15-hour window
where regime changes are infrequent.

All strings ASCII only (Windows UnicodeEncodeError prevention).
"""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.envs.trading_env import (
    BUY_FULL,
    BUY_HALF,
    CLOSE_ALL,
    HOLD,
    MARKET_FEATURE_INDICES,
    REGIME_INDICES,
    SELL_FULL,
    SELL_HALF,
)
from src.features.feature_engine import FEATURE_NAMES, FeatureEngine
from src.risk.risk_manager import RiskManager
from src.utils.logging import get_logger

log = get_logger(__name__)

# Map PPO action integer -> (command string, direction)
_ACTION_MAP: dict[int, tuple[str, int]] = {
    HOLD: ("HOLD", 0),
    BUY_HALF: ("BUY", 1),
    BUY_FULL: ("BUY", 1),
    SELL_HALF: ("SELL", -1),
    SELL_FULL: ("SELL", -1),
    CLOSE_ALL: ("CLOSE", 0),
}


class Orchestrator:
    """Central pipeline: bar data -> features -> LSTM -> PPO -> RiskManager -> command.

    Accepts injected model objects for testability.
    Use the from_registry_dirs() classmethod to load from saved checkpoints.

    Args:
        lstm_model:     PyTorch LSTM (LSTMSignalModel)
        ppo_model:      Stable-Baselines3 PPO instance
        scaler:         fitted sklearn scaler (48 input features)
        hmm_detector:   fitted HMMRegimeDetector, or None (regime defaults to trending)
        risk_manager:   RiskManager instance
        seq_len:        LSTM window length (must match training, default 60)
        buffer_size:    max M15 bars to keep in rolling buffer (min 200)
        sl_atr_mult:    SL distance = sl_atr_mult * ATR (default 1.5)
    """

    def __init__(
        self,
        lstm_model: torch.nn.Module,
        ppo_model: Any,
        scaler: Any,
        hmm_detector: Any | None,
        risk_manager: RiskManager,
        seq_len: int = 60,
        buffer_size: int = 500,
        sl_atr_mult: float = 1.5,
    ) -> None:
        self._lstm = lstm_model
        self._ppo = ppo_model
        self._scaler = scaler
        self._hmm = hmm_detector
        self._rm = risk_manager
        self.seq_len = seq_len
        self.buffer_size = buffer_size
        self.sl_atr_mult = sl_atr_mult
        self._engine = FeatureEngine()
        self._buffer: deque[dict] = deque(maxlen=buffer_size)

    @classmethod
    def from_registry_dirs(
        cls,
        lstm_registry_dir: str | Path,
        ppo_registry_dir: str | Path,
        hmm_path: str | Path | None,
        risk_manager: RiskManager,
        seq_len: int = 60,
        buffer_size: int = 500,
        sl_atr_mult: float = 1.5,
    ) -> "Orchestrator":
        """Load champion LSTM + PPO from registry directories.

        Args:
            hmm_path: path to HMMRegimeDetector .pkl; None or missing path
                      causes regime features to default to trending=1.
        """
        from src.models.hmm_regime import HMMRegimeDetector
        from src.models.model_registry import ModelRegistry
        from src.models.ppo_registry import PPORegistry

        lstm_model, scaler, _ = ModelRegistry(lstm_registry_dir).load_champion()
        ppo_model, _ = PPORegistry(ppo_registry_dir).load_champion()

        hmm: Any = None
        if hmm_path is not None:
            p = Path(hmm_path)
            if p.exists():
                hmm = HMMRegimeDetector.load(p)
            else:
                log.warning(f"HMM path not found: {p} -- regime features will default to trending")

        return cls(
            lstm_model=lstm_model,
            ppo_model=ppo_model,
            scaler=scaler,
            hmm_detector=hmm,
            risk_manager=risk_manager,
            seq_len=seq_len,
            buffer_size=buffer_size,
            sl_atr_mult=sl_atr_mult,
        )

    def process_bar(self, bar_data: dict) -> dict:
        """Process one M15 bar from the EA. Returns command dict.

        Returns:
            {"action": str, "lots": float, "sl_pts": float,
             "mode": "LIVE"|"PAPER", "reason": str}
        """
        equity = float(bar_data.get("account_equity", 10_000.0))
        spread_pts = float(bar_data.get("spread_pts", 30.0))
        atr = float(bar_data.get("atr", 0.0))
        is_news = bool(bar_data.get("is_news_blackout", False))

        ts = self._parse_ts(bar_data.get("timestamp", ""))

        # Detect day/week boundary before appending
        is_new_day = len(self._buffer) > 0 and self._is_new_day(ts)
        is_new_week = len(self._buffer) > 0 and self._is_new_week(ts)
        self._rm.update_equity(equity, is_new_day=is_new_day, is_new_week=is_new_week)

        self._buffer.append(bar_data)

        if len(self._buffer) < self.seq_len:
            return self._hold(f"warming_up_{len(self._buffer)}_of_{self.seq_len}")

        # Compute features and run LSTM
        try:
            probs, scaled_row, unscaled_row = self._compute_features_and_probs()
        except Exception as exc:  # noqa: BLE001
            log.warning(f"Feature/LSTM error: {exc}")
            return self._hold("feature_error")

        # Build PPO observation (21-dim, same layout as TradingEnv._get_obs())
        obs = self._build_obs(probs, scaled_row, bar_data)

        # PPO predict
        try:
            action_arr, _ = self._ppo.predict(obs, deterministic=True)
            action = int(action_arr)
        except Exception as exc:  # noqa: BLE001
            log.warning(f"PPO predict error: {exc}")
            return self._hold("ppo_error")

        cmd_str, direction = _ACTION_MAP[action]

        if action == CLOSE_ALL:
            return {"action": "CLOSE", "lots": 0.0, "sl_pts": 0.0,
                    "mode": self._rm.mode, "reason": "ppo_close"}

        if direction == 0:
            return self._hold("ppo_hold")

        # Validate with RiskManager
        approved, risk_reason = self._rm.check_entry(
            direction=direction,
            spread_pts=spread_pts,
            equity=equity,
            is_news_blackout=is_news,
            now=ts,
        )
        if not approved:
            log.info(f"Entry rejected: {risk_reason}")
            return self._hold(f"risk_{risk_reason}")

        # Compute LSTM confidence (max - second_max probability)
        sorted_p = sorted(float(x) for x in probs)
        confidence = sorted_p[-1] - sorted_p[-2]

        regime = self._get_regime_str(unscaled_row)
        lot = self._rm.compute_lot(
            equity=equity, atr=atr,
            lstm_confidence=confidence, regime=regime,
        )
        sl_pts = self.sl_atr_mult * atr

        return {
            "action": cmd_str,
            "lots": lot,
            "sl_pts": sl_pts,
            "mode": self._rm.mode,
            "reason": "",
        }

    # ------------------------------------------------------------------
    # Feature pipeline
    # ------------------------------------------------------------------

    def _compute_features_and_probs(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build 48-feature array and run LSTM.

        Returns:
            probs:       [p_flat, p_up, p_down] for the current bar, shape (3,)
            scaled_row:  scaled 48-feature row for the current bar, shape (48,)
            unscaled_row: NaN-replaced 48-feature row (unscaled), shape (48,)
        """
        m15_df = self._buffer_to_df()

        # Resample M15 -> H1 and H4
        m15_ts = m15_df.set_index("timestamp")
        h1_df = (
            m15_ts.resample("1h")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna(subset=["close"])
            .reset_index()
        )
        h4_df = (
            m15_ts.resample("4h")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna(subset=["close"])
            .reset_index()
        )

        # 42 FeatureEngine features
        features_df = self._engine.compute(m15_df, h1_df, h4_df)
        feat_42 = features_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
        n = len(feat_42)

        # 4 HMM regime features: [trending, ranging, volatile, confidence]
        regime_4 = self._compute_regime_features(h1_df, n)

        # 2 account features: equity_ratio, floating_pnl_pct
        # Use the most recent bar's account info
        last_bar = list(self._buffer)[-1]
        balance = float(last_bar.get("account_balance", 10_000.0))
        equity = float(last_bar.get("account_equity", balance))
        equity_ratio = (equity / balance) - 1.0 if balance > 0 else 0.0

        close_price = float(last_bar.get("close", 0.0))
        pos_dir = int(last_bar.get("pos_direction", 0))
        pos_open = float(last_bar.get("pos_open_price", 0.0))
        floating_pnl_pct = 0.0
        if pos_dir != 0 and pos_open > 0 and equity > 0:
            floating_pnl_pct = (close_price - pos_open) * pos_dir / equity

        account_2 = np.array([[equity_ratio, floating_pnl_pct]], dtype=np.float64)
        account_tiled = np.tile(account_2, (n, 1))

        # Full 48-feature array
        full_48 = np.hstack([feat_42, regime_4, account_tiled])
        full_48 = np.nan_to_num(full_48, nan=0.0)  # replace NaN before scaling
        unscaled_last = full_48[-1].copy()

        # Scale
        scaled = self._scaler.transform(full_48)

        # LSTM window: last seq_len rows
        if len(scaled) < self.seq_len:
            raise ValueError(f"Insufficient bars after feature computation: {len(scaled)}")
        window = scaled[-self.seq_len:]  # shape (seq_len, 48)
        x = torch.tensor(window[np.newaxis], dtype=torch.float32)  # (1, seq_len, 48)

        self._lstm.eval()
        with torch.no_grad():
            logits = self._lstm(x)          # (1, 3)
            probs = torch.softmax(logits, dim=1).squeeze(0).numpy()  # (3,)

        return probs, scaled[-1].astype(np.float32), unscaled_last

    def _compute_regime_features(
        self, h1_df: pd.DataFrame, n_m15: int
    ) -> np.ndarray:
        """Return shape (n_m15, 4) regime one-hot + confidence.

        Uses the most recent H1 HMM state for all rows (streaming approximation).
        Falls back to trending=1 when HMM unavailable or H1 data insufficient.
        """
        regime_4 = np.zeros((n_m15, 4), dtype=np.float64)
        if self._hmm is None or len(h1_df) < 20:
            regime_4[:, 0] = 1.0  # default: trending
            return regime_4
        try:
            states, confs = self._hmm.predict_with_confidence(h1_df)
            last_state = int(states[-1])
            last_conf = float(confs[-1])
            regime_4[:, last_state] = 1.0
            regime_4[:, 3] = last_conf
        except Exception as exc:  # noqa: BLE001
            log.warning(f"HMM predict failed: {exc} -- defaulting to trending")
            regime_4[:, 0] = 1.0
        return regime_4

    def _build_obs(
        self,
        probs: np.ndarray,
        scaled_row: np.ndarray,
        bar_data: dict,
    ) -> np.ndarray:
        """Build 21-dim obs matching TradingEnv._get_obs() layout.

        obs[0:4]   = [p_flat, p_up, p_down, confidence]
        obs[4:14]  = scaled_row[MARKET_FEATURE_INDICES]  (10 market features)
        obs[14:18] = [equity_ratio, floating_pnl_pct, n_positions, hours_held]
        obs[18:21] = scaled_row[REGIME_INDICES]  (3 regime features)
        """
        sorted_p = sorted(float(x) for x in probs)
        confidence = sorted_p[-1] - sorted_p[-2]
        lstm_signal = np.array([probs[0], probs[1], probs[2], confidence], dtype=np.float32)

        # Market and regime from SCALED features (matches TradingEnv which uses scaled array)
        market = scaled_row[MARKET_FEATURE_INDICES].astype(np.float32)
        regime = scaled_row[REGIME_INDICES].astype(np.float32)

        # Account state from bar_data
        balance = float(bar_data.get("account_balance", 10_000.0))
        equity = float(bar_data.get("account_equity", balance))
        equity_ratio = (equity / balance) - 1.0 if balance > 0 else 0.0

        close_price = float(bar_data.get("close", 0.0))
        pos_dir = int(bar_data.get("pos_direction", 0))
        pos_open = float(bar_data.get("pos_open_price", 0.0))
        floating_pnl_pct = 0.0
        if pos_dir != 0 and pos_open > 0 and equity > 0:
            floating_pnl_pct = (close_price - pos_open) * pos_dir / equity

        n_positions = float(int(bar_data.get("pos_count", 0)) > 0)

        hours_held = 0.0
        pos_open_time_str = str(bar_data.get("pos_open_time", ""))
        if pos_open_time_str:
            try:
                ts_bar = self._parse_ts(str(bar_data.get("timestamp", "")))
                ts_open = self._parse_ts(pos_open_time_str)
                hours_held = (ts_bar - ts_open).total_seconds() / 3600.0
            except (ValueError, TypeError, OverflowError):
                hours_held = 0.0

        account = np.array(
            [equity_ratio, floating_pnl_pct, n_positions, hours_held], dtype=np.float32
        )

        return np.concatenate([lstm_signal, market, account, regime])

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _buffer_to_df(self) -> pd.DataFrame:
        rows = list(self._buffer)
        return pd.DataFrame({
            "timestamp": pd.to_datetime(
                [r.get("timestamp", "") for r in rows], utc=True, errors="coerce"
            ),
            "open":   [float(r.get("open",   r.get("close", 0.0))) for r in rows],
            "high":   [float(r.get("high",   r.get("close", 0.0))) for r in rows],
            "low":    [float(r.get("low",    r.get("close", 0.0))) for r in rows],
            "close":  [float(r.get("close",  0.0)) for r in rows],
            "volume": [float(r.get("volume", 1.0)) for r in rows],
        })

    def _get_regime_str(self, unscaled_row: np.ndarray) -> str:
        """Extract regime label from unscaled one-hot at indices 42/43/44."""
        if float(unscaled_row[42]) > 0.5:
            return "trending"
        if float(unscaled_row[43]) > 0.5:
            return "ranging"
        if float(unscaled_row[44]) > 0.5:
            return "volatile"
        return "unknown"

    def _hold(self, reason: str) -> dict:
        return {"action": "HOLD", "lots": 0.0, "sl_pts": 0.0,
                "mode": self._rm.mode, "reason": reason}

    @staticmethod
    def _parse_ts(ts_str: str) -> datetime:
        try:
            return datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            return datetime.now(timezone.utc)

    def _is_new_day(self, ts: datetime) -> bool:
        try:
            last = list(self._buffer)[-1]
            last_ts = self._parse_ts(str(last.get("timestamp", "")))
            return last_ts.date() != ts.date()
        except Exception:  # noqa: BLE001
            return False

    def _is_new_week(self, ts: datetime) -> bool:
        try:
            last = list(self._buffer)[-1]
            last_ts = self._parse_ts(str(last.get("timestamp", "")))
            return last_ts.isocalendar()[1] != ts.isocalendar()[1]
        except Exception:  # noqa: BLE001
            return False
```

- [ ] **Step 4: Run tests**

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -m pytest tests/test_orchestrator.py -v
```

Expected: 4 passed (note: these tests run FeatureEngine with pandas_ta; may take 5-15s)

- [ ] **Step 5: Commit**

```powershell
git add src/server/orchestrator.py tests/test_orchestrator.py
git commit -m @'
feat: add Orchestrator pipeline (M15 bars -> LSTM -> PPO -> RiskManager -> command)

- Rolling 500-bar M15 buffer with H1/H4 resample
- FeatureEngine.compute() -> 42 features + HMM regime (4) + account (2) = 48
- LSTM inference over last 60 scaled rows -> probs
- Builds 21-dim TradingEnv-compatible obs for PPO
- from_registry_dirs() factory loads champion LSTM + PPO from disk
- 4 tests: warmup, buy action, hold, risk rejection

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
'@
```

---

## Task 3: ZeroMQ Server + CLI

**Files:**
- Modify: `pyproject.toml` — add pyzmq
- Create: `src/server/zmq_server.py`
- Create: `scripts/run_server.py`
- Create: `tests/test_zmq_server.py`

- [ ] **Step 1: Add pyzmq to pyproject.toml**

In `pyproject.toml`, add `"pyzmq>=25.0"` to the dependencies list after `"stable-baselines3>=2.3.0"`:

```toml
    "stable-baselines3>=2.3.0",
    "pyzmq>=25.0",
```

- [ ] **Step 2: Install pyzmq**

```powershell
pip install "pyzmq>=25.0"
```

Expected: Successfully installed pyzmq-...

- [ ] **Step 3: Write the failing tests**

```python
# tests/test_zmq_server.py
"""Tests for ZmqServer: unit tests for _handle and integration round-trip.

All ASCII strings.
"""
from __future__ import annotations

import json
import time

import pytest
import zmq

from src.server.zmq_server import ZmqServer


def _mock_fn(bar_data: dict) -> dict:
    """Returns BUY command for any input."""
    return {"action": "BUY", "lots": 0.03, "sl_pts": 22.5, "mode": "LIVE", "reason": ""}


def test_handle_valid_request():
    """_handle returns valid JSON for well-formed input."""
    server = ZmqServer(orchestrator_fn=_mock_fn)
    reply = server._handle('{"close": 2000.0, "spread_pts": 20.0}')
    cmd = json.loads(reply)
    assert cmd["action"] == "BUY"
    assert cmd["lots"] == pytest.approx(0.03)


def test_handle_malformed_json():
    """_handle returns HOLD with json_error reason for malformed JSON."""
    server = ZmqServer(orchestrator_fn=_mock_fn)
    reply = server._handle("not valid json {{{")
    cmd = json.loads(reply)
    assert cmd["action"] == "HOLD"
    assert "json_error" in cmd["reason"]


def test_handle_orchestrator_exception():
    """_handle catches exceptions from orchestrator_fn and returns HOLD."""
    def bad_fn(bar_data: dict) -> dict:
        raise RuntimeError("orchestrator blew up")

    server = ZmqServer(orchestrator_fn=bad_fn)
    reply = server._handle('{"close": 2000.0}')
    cmd = json.loads(reply)
    assert cmd["action"] == "HOLD"
    assert "orchestrator_error" in cmd["reason"]


def test_round_trip_background_thread():
    """Server running in background thread responds correctly to ZMQ client."""
    port = 5599  # use non-default port to avoid conflicts

    server = ZmqServer(
        orchestrator_fn=_mock_fn,
        bind_addr=f"tcp://*:{port}",
    )
    server.start(block=False)
    time.sleep(0.15)  # let server bind

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.connect(f"tcp://127.0.0.1:{port}")
    try:
        sock.send_string('{"close": 2000.0}')
        ready = sock.poll(timeout=2000)  # 2s
        assert ready, "No reply from server within 2 seconds"
        reply = sock.recv_string()
        cmd = json.loads(reply)
        assert cmd["action"] == "BUY"
    finally:
        server.stop()
        sock.close(linger=0)
        ctx.term()
```

- [ ] **Step 4: Run tests to verify they fail**

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -m pytest tests/test_zmq_server.py -v 2>&1 | Select-Object -First 20
```

Expected: ImportError for `src.server.zmq_server`

- [ ] **Step 5: Implement ZmqServer**

```python
# src/server/zmq_server.py
"""ZeroMQ REP server: receives M15 bar data from MT5 EA and returns trade commands.

Protocol (JSON over ZMQ REQ/REP):
  Request:  bar_data dict (see Orchestrator.process_bar docstring)
  Reply:    command dict {"action": str, "lots": float, "sl_pts": float,
                          "mode": str, "reason": str}

Listens on tcp://*:5555 by default (same host as MT5 on Windows VPS).
Never crashes on malformed requests -- returns HOLD with error reason.
ASCII-only strings (Windows UnicodeEncodeError prevention).
"""
from __future__ import annotations

import json
import threading
from typing import Callable

import zmq

from src.utils.logging import get_logger

log = get_logger(__name__)

DEFAULT_PORT: int = 5555
DEFAULT_ADDR: str = f"tcp://*:{DEFAULT_PORT}"

# JSON template for error replies (pre-serialized for speed)
_ERR_CMD = {"action": "HOLD", "lots": 0.0, "sl_pts": 0.0, "mode": "LIVE", "reason": ""}


class ZmqServer:
    """ZeroMQ REP socket server that calls orchestrator_fn on each received bar.

    Args:
        orchestrator_fn: callable(bar_data: dict) -> command_dict
        bind_addr:       ZMQ bind address (default "tcp://*:5555")
    """

    def __init__(
        self,
        orchestrator_fn: Callable[[dict], dict],
        bind_addr: str = DEFAULT_ADDR,
    ) -> None:
        self._fn = orchestrator_fn
        self._bind_addr = bind_addr
        self._running = False
        self._ctx: zmq.Context | None = None
        self._socket: zmq.Socket | None = None

    def start(self, *, block: bool = True) -> None:
        """Start the server loop.

        Args:
            block: if True, runs in caller thread (blocking).
                   if False, runs in background daemon thread.
        """
        if block:
            self._serve()
        else:
            t = threading.Thread(target=self._serve, daemon=True, name="ZmqServerThread")
            t.start()

    def stop(self) -> None:
        """Signal the server loop to exit on the next receive timeout."""
        self._running = False
        if self._socket is not None:
            try:
                self._socket.close(linger=0)
            except Exception:  # noqa: BLE001
                pass

    def _serve(self) -> None:
        """Main REP loop. Blocks until stop() is called."""
        self._ctx = zmq.Context()
        self._socket = self._ctx.socket(zmq.REP)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.RCVTIMEO, 1000)  # 1s timeout enables graceful stop
        self._socket.bind(self._bind_addr)
        self._running = True
        log.info(f"ZMQ server listening on {self._bind_addr}")

        try:
            while self._running:
                try:
                    raw = self._socket.recv_string()
                except zmq.Again:
                    continue  # receive timeout: re-check _running
                except zmq.ZMQError:
                    break  # socket closed by stop()

                reply = self._handle(raw)
                try:
                    self._socket.send_string(reply)
                except zmq.ZMQError:
                    break
        finally:
            if not self._socket.closed:
                self._socket.close(linger=0)
            self._ctx.term()
            log.info("ZMQ server stopped")

    def _handle(self, raw: str) -> str:
        """Process one message. Returns JSON reply string. Never raises."""
        try:
            bar_data = json.loads(raw)
        except json.JSONDecodeError as exc:
            log.warning(f"JSON decode error: {exc!r}")
            return json.dumps({**_ERR_CMD, "reason": "json_error"})

        try:
            cmd = self._fn(bar_data)
        except Exception as exc:  # noqa: BLE001
            log.warning(f"Orchestrator error: {exc!r}")
            return json.dumps({**_ERR_CMD, "reason": "orchestrator_error"})

        return json.dumps(cmd)
```

- [ ] **Step 6: Implement run_server.py**

```python
# scripts/run_server.py
"""CLI to start the ZeroMQ trading server.

Usage:
    python scripts/run_server.py
    python scripts/run_server.py --port 5555 --paper-mode
    python scripts/run_server.py --help

Loads champion LSTM + PPO + HMM from registry directories, creates
RiskManager and Orchestrator, then starts the ZeroMQ REP server.
ASCII-only strings (Windows UnicodeEncodeError prevention).
"""
from __future__ import annotations

import click

from src.utils.logging import get_logger, setup_logging

log = get_logger(__name__)


@click.command()
@click.option(
    "--lstm-registry",
    default="data/models/registry",
    show_default=True,
    type=click.Path(),
    help="LSTM ModelRegistry directory",
)
@click.option(
    "--ppo-registry",
    default="data/models/ppo_registry",
    show_default=True,
    type=click.Path(),
    help="PPO PPORegistry directory",
)
@click.option(
    "--hmm-path",
    default="data/models/hmm_regime.pkl",
    show_default=True,
    type=click.Path(),
    help="HMMRegimeDetector .pkl file (optional)",
)
@click.option("--port", default=5555, show_default=True, type=int, help="ZMQ REP port")
@click.option(
    "--initial-equity",
    default=10_000.0,
    show_default=True,
    type=float,
    help="Starting equity for RiskManager tracking",
)
@click.option(
    "--paper-mode",
    is_flag=True,
    default=False,
    help="Start in PAPER mode (signals logged, no real orders sent to EA)",
)
@click.option(
    "--seq-len",
    default=60,
    show_default=True,
    type=int,
    help="LSTM window length (must match training)",
)
def cli(
    lstm_registry: str,
    ppo_registry: str,
    hmm_path: str,
    port: int,
    initial_equity: float,
    paper_mode: bool,
    seq_len: int,
) -> None:
    """Start the ZeroMQ trading server.

    MT5 EA connects as REQ client; each M15 bar triggers LSTM + PPO inference
    and returns a trade command (BUY/SELL/CLOSE/HOLD).
    """
    setup_logging()
    log.info(f"Starting trading server on port {port}")

    from src.risk.risk_manager import RiskManager
    from src.server.orchestrator import Orchestrator
    from src.server.zmq_server import ZmqServer

    risk_manager = RiskManager(initial_equity=initial_equity)
    if paper_mode:
        risk_manager.mode = "PAPER"  # type: ignore[assignment]
        log.info("PAPER mode: signals logged but no real orders sent to EA")

    log.info("Loading champion LSTM + PPO + HMM models...")
    orch = Orchestrator.from_registry_dirs(
        lstm_registry_dir=lstm_registry,
        ppo_registry_dir=ppo_registry,
        hmm_path=hmm_path,
        risk_manager=risk_manager,
        seq_len=seq_len,
    )

    server = ZmqServer(
        orchestrator_fn=orch.process_bar,
        bind_addr=f"tcp://*:{port}",
    )

    log.info(f"Server ready. Mode: {risk_manager.mode}. Waiting for MT5 EA on port {port}...")
    server.start(block=True)


if __name__ == "__main__":
    cli()
```

- [ ] **Step 7: Run all tests**

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -m pytest tests/test_zmq_server.py -v
```

Expected: 4 passed

- [ ] **Step 8: Verify CLI help**

```powershell
$env:PYTHONIOENCODING = "utf-8"
python scripts/run_server.py --help
```

Expected: Shows all 7 options (--lstm-registry, --ppo-registry, --hmm-path, --port, --initial-equity, --paper-mode, --seq-len)

- [ ] **Step 9: Commit**

```powershell
git add pyproject.toml src/server/zmq_server.py scripts/run_server.py tests/test_zmq_server.py
git commit -m @'
feat: add ZeroMQ trading server and run_server.py CLI

- ZmqServer: REP socket loop, 1s recv timeout for graceful stop
- _handle: catches JSON parse errors and orchestrator exceptions -> HOLD reply
- run_server.py: CLI with 7 options; loads champion LSTM+PPO, starts server
- pyzmq>=25.0 added to dependencies
- 4 tests: unit _handle, round-trip background thread

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
'@
```

---

## Task 4: MQL5 EA

**Files:**
- Create: `mql5/TrendFollowingEA.mq5`

**Prerequisites (manual, one-time):**
1. Download mql5-zmq library: https://github.com/dingmaotu/mql4-lib
2. Copy the `MQL4/Include/Zmq/` folder to `MT5_DATA_DIR/MQL5/Include/Zmq/`
3. Copy `libzmq.dll` to `MT5_DATA_DIR/MQL5/Libraries/`
4. In MetaEditor: compile TrendFollowingEA.mq5 (no errors expected)
5. Attach EA to XAUUSD M15 chart with Python server running

- [ ] **Step 1: Create mql5 directory and EA file**

```powershell
New-Item -ItemType Directory -Force -Path "C:\Trend following\mql5"
```

- [ ] **Step 2: Write the EA**

```mql5
//+------------------------------------------------------------------+
//|                                       TrendFollowingEA.mq5       |
//|   MT5 client EA for Python AI trading server (ZeroMQ REQ/REP)   |
//|                                                                   |
//|   SETUP:                                                          |
//|   1. Download mql4-lib: https://github.com/dingmaotu/mql4-lib   |
//|   2. Copy Zmq/ folder to MQL5/Include/                          |
//|   3. Copy libzmq.dll to MQL5/Libraries/                         |
//|   4. Start Python server: python scripts/run_server.py          |
//|   5. Attach EA to XAUUSD M15 chart                              |
//|                                                                   |
//|   DESIGN:                                                         |
//|   - Detects M15 bar close via OnTick() timestamp change         |
//|   - Sends JSON bar data to Python server (ZMQ REQ)              |
//|   - Receives JSON trade command (ZMQ REP)                       |
//|   - Executes BUY/SELL/CLOSE/HOLD                                |
//|   - Trailing SL: mirrors Python Backtester logic exactly        |
//|   - All Print() strings ASCII only                              |
//+------------------------------------------------------------------+
#property copyright "TrendFollowingBot"
#property version   "1.00"
#property strict

#include <Zmq/Context.mqh>
#include <Zmq/Socket.mqh>
#include <Zmq/Message.mqh>

//--- Input parameters
input string InpServerAddr   = "tcp://127.0.0.1:5555"; // Python server address
input int    InpTimeoutMs    = 3000;                    // ZMQ recv timeout ms
input double InpSlAtrMult    = 1.5;                     // SL = InpSlAtrMult * ATR14
input double InpMinLot       = 0.01;                    // Min lot size
input double InpMaxLot       = 1.0;                     // Max lot size
input bool   InpPaperMode    = false;                   // Log signals, skip orders
input int    InpMagicNumber  = 202600;                  // Magic number for orders

//--- ZeroMQ objects (global scope for lifetime management)
Context g_ctx("TrendFollowingEA");
Socket  g_req(g_ctx, ZMQ_REQ);
bool    g_connected = false;

//--- State
datetime g_last_bar_time = 0;  // timestamp of last processed M15 bar
double   g_position_sl   = 0;  // current SL price (updated by trailing logic)
ulong    g_ticket        = 0;  // current open position ticket (0 = no position)

//+------------------------------------------------------------------+
//| Expert initialization                                            |
//+------------------------------------------------------------------+
int OnInit()
{
   g_req.setLinger(0);
   g_req.setSendHighWaterMark(1);
   g_req.setReceiveHighWaterMark(1);
   g_req.setSendTimeout(InpTimeoutMs);
   g_req.setReceiveTimeout(InpTimeoutMs);

   if(!g_req.connect(InpServerAddr))
   {
      Print("ERROR: ZMQ connect failed to ", InpServerAddr);
      return(INIT_FAILED);
   }

   g_connected = true;
   PrintFormat("TrendFollowingEA: connected to %s", InpServerAddr);
   if(InpPaperMode)
      Print("PAPER MODE: signals logged, no real orders");
   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| Expert deinitialization                                          |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   if(g_connected)
   {
      g_req.disconnect(InpServerAddr);
      g_connected = false;
   }
   g_ctx.destroy();
   Print("TrendFollowingEA: deinitialized");
}

//+------------------------------------------------------------------+
//| Tick handler: detect M15 bar close                              |
//+------------------------------------------------------------------+
void OnTick()
{
   datetime bar0_time = iTime(_Symbol, PERIOD_M15, 0);
   if(bar0_time == g_last_bar_time)
      return;  // same M15 bar still forming
   g_last_bar_time = bar0_time;
   ProcessClosedBar();
}

//+------------------------------------------------------------------+
//| Process the just-closed M15 bar                                 |
//+------------------------------------------------------------------+
void ProcessClosedBar()
{
   // Closed bar is at index 1
   double bar_open   = iOpen (_Symbol, PERIOD_M15, 1);
   double bar_high   = iHigh (_Symbol, PERIOD_M15, 1);
   double bar_low    = iLow  (_Symbol, PERIOD_M15, 1);
   double bar_close  = iClose(_Symbol, PERIOD_M15, 1);
   long   bar_volume = iVolume(_Symbol, PERIOD_M15, 1);
   datetime bar_time = iTime(_Symbol, PERIOD_M15, 1);

   double spread_pts = (double)SymbolInfoInteger(_Symbol, SYMBOL_SPREAD);
   double atr        = ComputeATR14();
   int    hour_utc   = (int)TimeHour(TimeGMT());

   double account_balance = AccountInfoDouble(ACCOUNT_BALANCE);
   double account_equity  = AccountInfoDouble(ACCOUNT_EQUITY);

   // Refresh position state
   int    pos_count      = 0;
   int    pos_direction  = 0;
   double pos_open_price = 0.0;
   double pos_profit     = 0.0;
   string pos_open_time  = "";

   if(g_ticket != 0 && !PositionSelectByTicket(g_ticket))
      g_ticket = 0;

   if(g_ticket != 0)
   {
      pos_count     = 1;
      pos_direction = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) ? 1 : -1;
      pos_open_price = PositionGetDouble(POSITION_PRICE_OPEN);
      pos_profit     = PositionGetDouble(POSITION_PROFIT);

      // Build ISO-like open time string
      datetime pos_open_dt = (datetime)PositionGetInteger(POSITION_TIME);
      MqlDateTime pdt;
      TimeToStruct(pos_open_dt, pdt);
      pos_open_time = StringFormat("%04d-%02d-%02dT%02d:%02d:%02d+00:00",
                                   pdt.year, pdt.mon, pdt.day,
                                   pdt.hour, pdt.min, pdt.sec);

      // Apply trailing stop (mirrors Python Backtester)
      if(atr > 0.0)
         UpdateTrailingStop(bar_close, atr);
   }

   // Build ISO bar timestamp
   MqlDateTime bdt;
   TimeToStruct(bar_time, bdt);
   string ts = StringFormat("%04d-%02d-%02dT%02d:%02d:%02d+00:00",
                            bdt.year, bdt.mon, bdt.day,
                            bdt.hour, bdt.min, bdt.sec);

   // Build JSON request string
   string req_json = StringFormat(
      "{\"timestamp\":\"%s\","
      "\"open\":%.5f,\"high\":%.5f,\"low\":%.5f,\"close\":%.5f,"
      "\"volume\":%d,\"spread_pts\":%.2f,\"atr\":%.5f,\"hour_utc\":%d,"
      "\"account_balance\":%.2f,\"account_equity\":%.2f,"
      "\"pos_count\":%d,\"pos_direction\":%d,"
      "\"pos_open_price\":%.5f,\"pos_open_time\":\"%s\","
      "\"pos_profit\":%.2f,\"is_news_blackout\":false}",
      ts,
      bar_open, bar_high, bar_low, bar_close,
      (int)bar_volume, spread_pts, atr, hour_utc,
      account_balance, account_equity,
      pos_count, pos_direction,
      pos_open_price, pos_open_time,
      pos_profit
   );

   // Send to Python server and receive reply
   string rep_json = SendRequest(req_json);
   if(rep_json == "")
   {
      Print("WARNING: no reply from server -- HOLD this bar");
      return;
   }

   // Parse reply fields
   string action = JsonExtractString(rep_json, "action");
   double lots   = JsonExtractDouble(rep_json, "lots");
   double sl_pts = JsonExtractDouble(rep_json, "sl_pts");
   string mode   = JsonExtractString(rep_json, "mode");
   string reason = JsonExtractString(rep_json, "reason");

   PrintFormat("BAR %s | action=%s lots=%.2f sl_pts=%.2f mode=%s reason=%s",
               ts, action, lots, sl_pts, mode, reason);

   if(InpPaperMode || mode == "PAPER")
   {
      Print("PAPER: signal logged, skipping order execution");
      return;
   }

   // Execute trade command
   if(action == "BUY" && g_ticket == 0)
      OpenPosition(ORDER_TYPE_BUY, lots, sl_pts);
   else if(action == "SELL" && g_ticket == 0)
      OpenPosition(ORDER_TYPE_SELL, lots, sl_pts);
   else if(action == "CLOSE" && g_ticket != 0)
      ClosePosition();
   // HOLD: do nothing
}

//+------------------------------------------------------------------+
//| Open a new position                                              |
//+------------------------------------------------------------------+
void OpenPosition(ENUM_ORDER_TYPE order_type, double lots, double sl_pts)
{
   // Clip and round lot to broker minimum step
   double lot_step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
   if(lot_step <= 0) lot_step = 0.01;
   lots = MathFloor(lots / lot_step) * lot_step;
   lots = MathMax(InpMinLot, MathMin(InpMaxLot, lots));

   double point  = SymbolInfoDouble(_Symbol, SYMBOL_POINT);
   double ask    = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double bid    = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double price, sl;

   if(order_type == ORDER_TYPE_BUY)
   {
      price = ask;
      sl    = price - sl_pts * point;
   }
   else
   {
      price = bid;
      sl    = price + sl_pts * point;
   }

   MqlTradeRequest req = {};
   MqlTradeResult  res = {};
   req.action    = TRADE_ACTION_DEAL;
   req.symbol    = _Symbol;
   req.volume    = lots;
   req.type      = order_type;
   req.price     = price;
   req.sl        = sl;
   req.tp        = 0.0;
   req.deviation = 5;
   req.magic     = InpMagicNumber;
   req.comment   = "TFBot";

   if(!OrderSend(req, res))
   {
      PrintFormat("ERROR: OrderSend failed retcode=%d", (int)res.retcode);
      return;
   }

   g_ticket      = res.deal;
   g_position_sl = sl;
   PrintFormat("OPENED %s %.2f lots @ %.5f SL=%.5f ticket=%d",
               (order_type == ORDER_TYPE_BUY) ? "BUY" : "SELL",
               lots, price, sl, g_ticket);
}

//+------------------------------------------------------------------+
//| Close the open position at market                               |
//+------------------------------------------------------------------+
void ClosePosition()
{
   if(g_ticket == 0) return;
   if(!PositionSelectByTicket(g_ticket))
   {
      g_ticket = 0;
      return;
   }

   MqlTradeRequest req = {};
   MqlTradeResult  res = {};
   req.action    = TRADE_ACTION_DEAL;
   req.symbol    = _Symbol;
   req.volume    = PositionGetDouble(POSITION_VOLUME);
   req.type      = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY)
                   ? ORDER_TYPE_SELL : ORDER_TYPE_BUY;
   req.price     = (req.type == ORDER_TYPE_BUY)
                   ? SymbolInfoDouble(_Symbol, SYMBOL_ASK)
                   : SymbolInfoDouble(_Symbol, SYMBOL_BID);
   req.deviation = 5;
   req.magic     = InpMagicNumber;
   req.comment   = "TFBot_close";

   if(!OrderSend(req, res))
      PrintFormat("ERROR: ClosePosition failed retcode=%d", (int)res.retcode);
   else
   {
      PrintFormat("CLOSED position ticket=%d", g_ticket);
      g_ticket      = 0;
      g_position_sl = 0.0;
   }
}

//+------------------------------------------------------------------+
//| Trailing stop -- mirrors Python Backtester trailing logic       |
//|                                                                   |
//| Thresholds (same as Backtester and TradingEnv):                 |
//|   unrealized >= 3*ATR: trail SL = price - dir*1.5*ATR          |
//|   unrealized >= 2*ATR: trail SL = price - dir*1.0*ATR          |
//|   unrealized >= 1*ATR: move SL to breakeven (entry price)       |
//+------------------------------------------------------------------+
void UpdateTrailingStop(double close_price, double atr)
{
   if(g_ticket == 0) return;
   if(!PositionSelectByTicket(g_ticket)) { g_ticket = 0; return; }

   int    pos_dir = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) ? 1 : -1;
   double entry   = PositionGetDouble(POSITION_PRICE_OPEN);
   double unrealized = (close_price - entry) * pos_dir;

   double new_sl = g_position_sl;

   if(unrealized >= 3.0 * atr)
      new_sl = close_price - pos_dir * 1.5 * atr;
   else if(unrealized >= 2.0 * atr)
      new_sl = close_price - pos_dir * 1.0 * atr;
   else if(unrealized >= 1.0 * atr)
      new_sl = entry;

   // Only tighten stop (never widen it)
   bool should_update = (pos_dir == 1)
                        ? (new_sl > g_position_sl)
                        : (new_sl < g_position_sl);
   if(!should_update) return;

   MqlTradeRequest req = {};
   MqlTradeResult  res = {};
   req.action   = TRADE_ACTION_SLTP;
   req.symbol   = _Symbol;
   req.position = g_ticket;
   req.sl       = new_sl;
   req.tp       = PositionGetDouble(POSITION_TP);

   if(OrderSend(req, res))
   {
      g_position_sl = new_sl;
      PrintFormat("TRAILING SL updated: %.5f", new_sl);
   }
   else
      PrintFormat("WARNING: SLTP update failed retcode=%d", (int)res.retcode);
}

//+------------------------------------------------------------------+
//| Compute ATR(14) from last 15 closed M15 bars                   |
//+------------------------------------------------------------------+
double ComputeATR14()
{
   double h[], l[], c[];
   // Copy 15 bars starting from index 1 (closed bars only)
   if(CopyHigh (_Symbol, PERIOD_M15, 1, 15, h) < 15) return 0.0;
   if(CopyLow  (_Symbol, PERIOD_M15, 1, 15, l) < 15) return 0.0;
   if(CopyClose(_Symbol, PERIOD_M15, 1, 15, c) < 15) return 0.0;

   double sum_tr = 0.0;
   for(int i = 0; i < 14; i++)
   {
      // True Range = max(H-L, |H-Cprev|, |L-Cprev|)
      double tr = MathMax(h[i] - l[i],
                  MathMax(MathAbs(h[i] - c[i + 1]),
                          MathAbs(l[i] - c[i + 1])));
      sum_tr += tr;
   }
   return sum_tr / 14.0;
}

//+------------------------------------------------------------------+
//| Send ZMQ request, return reply string (empty string on error)  |
//+------------------------------------------------------------------+
string SendRequest(const string json_str)
{
   if(!g_connected) return "";

   ZmqMsg req_msg(json_str);
   if(!g_req.send(req_msg, false))
   {
      Print("ERROR: ZMQ send failed");
      return "";
   }

   ZmqMsg rep_msg;
   if(!g_req.recv(rep_msg, false))
   {
      Print("ERROR: ZMQ recv timeout -- server may be down");
      return "";
   }
   return rep_msg.getData();
}

//+------------------------------------------------------------------+
//| Extract string value from flat JSON (key:"value" format)       |
//+------------------------------------------------------------------+
string JsonExtractString(const string json, const string key)
{
   string search = "\"" + key + "\":\"";
   int pos = StringFind(json, search);
   if(pos < 0) return "";
   pos += StringLen(search);
   int end = StringFind(json, "\"", pos);
   if(end < 0) return "";
   return StringSubstr(json, pos, end - pos);
}

//+------------------------------------------------------------------+
//| Extract double value from flat JSON (key:number format)        |
//+------------------------------------------------------------------+
double JsonExtractDouble(const string json, const string key)
{
   string search = "\"" + key + "\":";
   int pos = StringFind(json, search);
   if(pos < 0) return 0.0;
   pos += StringLen(search);
   int end_comma = StringFind(json, ",", pos);
   int end_brace = StringFind(json, "}", pos);
   int end;
   if(end_comma < 0)      end = end_brace;
   else if(end_brace < 0) end = end_comma;
   else                   end = (int)MathMin(end_comma, end_brace);
   if(end < 0) return 0.0;
   return StringToDouble(StringSubstr(json, pos, end - pos));
}
//+------------------------------------------------------------------+
```

- [ ] **Step 3: Commit**

```powershell
git add mql5/TrendFollowingEA.mq5
git commit -m @'
feat: add MQL5 EA client (TrendFollowingEA.mq5)

- ZeroMQ REQ socket connects to Python server on tcp://127.0.0.1:5555
- OnTick() detects M15 bar close via timestamp change
- Sends OHLCV + account + position JSON to Python server
- Executes BUY/SELL/CLOSE/HOLD commands from server reply
- Trailing SL mirrors Python Backtester logic (1x ATR=BE, 2x=trail, 3x=wide trail)
- ComputeATR14() from last 15 closed bars
- JSON helpers: JsonExtractString, JsonExtractDouble
- PAPER mode: logs signals, skips order execution
- ASCII-only Print() strings

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
'@
```

---

## Task 5: Final Verification + Tag

**Files:** No new files

- [ ] **Step 1: Run full test suite**

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -m pytest tests/ -v
```

Expected output (count will be higher than 23 from Phase 5 since Phase 6 adds more):
```
tests/test_backtester.py         5 passed
tests/test_backtest_metrics.py   5 passed
tests/test_trading_env.py        5 passed
tests/test_ppo_agent.py          3 passed
tests/test_ppo_registry.py       5 passed
tests/test_risk_manager.py      12 passed
tests/test_orchestrator.py       4 passed
tests/test_zmq_server.py         4 passed
```

Expected: 43 passed (or more if earlier phases had additional tests)

- [ ] **Step 2: Verify run_server.py help**

```powershell
$env:PYTHONIOENCODING = "utf-8"
python scripts/run_server.py --help
```

Expected: Shows all 7 options with defaults

- [ ] **Step 3: Verify imports are clean**

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -c "from src.risk.risk_manager import RiskManager; from src.server.orchestrator import Orchestrator; from src.server.zmq_server import ZmqServer; print('All imports OK')"
```

Expected: `All imports OK`

- [ ] **Step 4: Tag phase6-complete**

```powershell
git tag phase6-complete
git tag -l "phase*"
```

Expected tags: phase1-complete, phase2-complete, phase3-ready, phase4-complete, phase5-complete, phase6-complete

- [ ] **Step 5: Final commit if needed**

If any test fixes were needed:

```powershell
git add -u
git commit -m @'
fix: phase6 final verification fixes

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
'@
```

---

## Self-Review Checklist

**Spec coverage:**
- [x] 6.1 Hard rules: daily loss, weekly loss, max drawdown, consecutive losses, max positions, spread filter, news blackout -> RiskManager.check_entry()
- [x] 6.2 Dynamic position sizing: confidence mult, regime mult, performance mult, drawdown throttle -> RiskManager.compute_lot()
- [x] 6.3 Dynamic SL/TP trailing logic -> TradingEnv (already built), MQL5 EA UpdateTrailingStop()
- [x] 6.4 Circuit breaker: daily loss >= 1.5% OR rolling win rate < 40% -> PAPER mode
- [x] Section 2 architecture: ZeroMQ REQ/REP server
- [x] Section 3.2 data schema: JSON protocol with all required fields
- [x] Section 10 project structure: mql5/TrendFollowingEA.mq5

**No placeholders:** All code is complete. No TBD, TODO, or placeholder steps.

**Type consistency:**
- `RiskManager.check_entry()` returns `tuple[bool, str]` throughout
- `RiskManager.compute_lot()` returns `float` throughout
- `Orchestrator.process_bar()` returns `dict` with keys: action, lots, sl_pts, mode, reason
- `ZmqServer._handle()` returns `str` (JSON) throughout
- `_ACTION_MAP` keys are int constants matching `src.envs.trading_env` constants
