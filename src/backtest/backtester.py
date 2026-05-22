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
    **dict.fromkeys(range(0, 8), 35.0),     # Asian
    **dict.fromkeys(range(8, 17), 20.0),    # London
    **dict.fromkeys(range(17, 22), 25.0),   # NY
    **dict.fromkeys(range(22, 24), 30.0),   # Late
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
