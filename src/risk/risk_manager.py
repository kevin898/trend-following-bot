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
                # Each loss beyond the threshold resets the 4h clock (intentional: late-session loss runs push the pause into the next session)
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
            direction:        1=BUY, -1=SELL
            spread_pts:       current spread in price points
            equity:           current account equity in USD
            is_news_blackout: True when within +-15 min of high-impact news
            now:              current UTC datetime (defaults to system clock)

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

        # Stepped drawdown throttle (spec: 1.0 if <2%, 0.7 if <3.5%, 0.5 if >=3.5%)
        if self._equity_peak > 0:
            dd = (self._equity_peak - equity) / self._equity_peak
            if dd < 0.02:
                drawdown_throttle = 1.0
            elif dd < 0.035:
                drawdown_throttle = 0.7
            else:
                drawdown_throttle = 0.5
            risk *= drawdown_throttle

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

        # Condition 2: rolling 50-trade win rate < 40% (need >=10 samples)
        if len(self._recent_outcomes) >= 10:
            win_rate = sum(self._recent_outcomes) / len(self._recent_outcomes)
            if win_rate < CIRCUIT_BREAKER_WIN_RATE:
                log.warning(
                    f"CIRCUIT BREAKER: rolling_win_rate={win_rate:.1%} < "
                    f"{CIRCUIT_BREAKER_WIN_RATE:.0%} -> PAPER mode"
                )
                self.mode = "PAPER"
