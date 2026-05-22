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

# Spread in price points by UTC hour -- mirrors Backtester._SPREAD_BY_HOUR exactly.
# 1 point = $1 per lot for XAU.
_SPREAD_BY_HOUR: dict[int, float] = {
    **dict.fromkeys(range(0, 8), 35.0),     # Asian
    **dict.fromkeys(range(8, 17), 20.0),    # London
    **dict.fromkeys(range(17, 22), 25.0),   # NY
    **dict.fromkeys(range(22, 24), 30.0),   # Late
}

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

    Entry cost mirrors Backtester: spread (from _SPREAD_BY_HOUR keyed by hours_utc)
    is applied at open so that PPO trains against the same cost model used in
    historical backtests.

    Args:
        features:              scaled feature array, shape (n_bars, 48)
        probs:                 LSTM probs [p_flat, p_up, p_down], shape (n_bars, 3)
        close, high, low:      price arrays, shape (n_bars,)
        atr:                   ATR(14) values, shape (n_bars,)
        hours_utc:             hour of day 0-23 UTC, shape (n_bars,) -- used for
                               session-variable spread (Asian/London/NY/Late)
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
        if not (0 <= action <= 5):
            raise ValueError(f"Invalid action {action}: must be in [0, 5]")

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

        elif action in (BUY_HALF, BUY_FULL) and self._open_trade is None and a > 0:
            reward += self._open_trade_action(1, c, a, _LOT_MULT[action])

        elif action in (SELL_HALF, SELL_FULL) and self._open_trade is None and a > 0:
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
        """Open a new trade. Returns 0.0 (cost is fully realized at close via net_pnl_pct)."""
        lot = self._compute_lot_size(atr) * lot_mult
        lot = float(np.clip(round(lot, 2), self.min_lot, self.max_lot))
        spread = _SPREAD_BY_HOUR.get(int(self._hours_utc[self._bar]), 30.0)
        entry_px = close_price + direction * (spread / 2.0 + self.slippage_pts)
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
        # No immediate reward at open; reward is fully realized at close via net_pnl_pct
        return 0.0

    def _close_trade(
        self, trade: Trade, exit_price: float, exit_bar: int, reason: str
    ) -> float:
        """Close trade. Returns net_pnl_pct (gross_pnl - commission) / entry_equity."""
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

        # Reward = (gross_pnl - commission) / entry_equity = net_pnl_pct
        # Commission is not subtracted a second time here; it is already in net_pnl.
        return trade.net_pnl_pct

    def _compute_lot_size(self, atr: float) -> float:
        """risk_amount / (sl_distance * point_value_per_lot)."""
        risk_amount = self._equity * self.base_risk_pct
        sl_distance = self.sl_atr_mult * atr
        if sl_distance <= 0:
            return self.min_lot
        lot = risk_amount / (sl_distance * self.point_value_per_lot)
        return float(np.clip(round(lot, 2), self.min_lot, self.max_lot))
