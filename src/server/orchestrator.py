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
        # Position lifecycle tracking for RiskManager updates
        self._prev_pos_count: int = 0
        self._prev_pos_dir: int = 0
        self._prev_pos_profit: float = 0.0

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
        """Load champion LSTM + PPO from registry directories."""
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
                log.warning(
                    "HMM path not found: %s -- regime features will default to trending",
                    str(p),
                )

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
        """Process one M15 bar. Returns command dict.

        Returns:
            {"action": str, "lots": float, "sl_pts": float,
             "mode": "LIVE"|"PAPER", "reason": str}
        """
        equity = float(bar_data.get("account_equity", 10_000.0))
        spread_pts = float(bar_data.get("spread_pts", 30.0))
        atr = float(bar_data.get("atr", 0.0))
        is_news = bool(bar_data.get("is_news_blackout", False))
        ts = self._parse_ts(bar_data.get("timestamp", ""))

        has_prev = len(self._buffer) > 0
        if has_prev:
            prev_ts = self._parse_ts(str(self._buffer[-1].get("timestamp", "")))
            is_new_day = self._is_new_day(ts, prev_ts)
            is_new_week = self._is_new_week(ts, prev_ts)
        else:
            is_new_day = False
            is_new_week = False
        self._rm.update_equity(equity, is_new_day=is_new_day, is_new_week=is_new_week)

        self._buffer.append(bar_data)

        # --- Position lifecycle: update RiskManager from EA-reported state ---
        cur_pos_count = int(bar_data.get("pos_count", 0))
        cur_pos_dir = int(bar_data.get("pos_direction", 0))
        cur_pos_profit = float(bar_data.get("pos_profit", 0.0))

        if self._prev_pos_count == 0 and cur_pos_count == 1:
            # EA confirmed a new position opened (bar after the BUY/SELL command)
            self._rm.on_position_opened(cur_pos_dir)
        elif self._prev_pos_count == 1 and cur_pos_count == 0:
            # EA confirmed position is closed; use last bar's profit as win/loss signal
            is_win = self._prev_pos_profit > 0.0
            self._rm.on_position_closed(self._prev_pos_dir, is_win=is_win, now=ts)

        self._prev_pos_count = cur_pos_count
        self._prev_pos_dir = cur_pos_dir if cur_pos_count > 0 else self._prev_pos_dir
        self._prev_pos_profit = cur_pos_profit

        if len(self._buffer) < self.seq_len:
            return self._hold("warming_up_%d_of_%d" % (len(self._buffer), self.seq_len))

        balance = float(bar_data.get("account_balance", 10_000.0))
        equity_ratio = (equity / balance) - 1.0 if balance > 0 else 0.0
        pos_dir = int(bar_data.get("pos_direction", 0))
        pos_open = float(bar_data.get("pos_open_price", 0.0))
        close_price = float(bar_data.get("close", 0.0))
        floating_pnl_pct = 0.0
        if pos_dir != 0 and pos_open > 0 and equity > 0:
            floating_pnl_pct = (close_price - pos_open) * pos_dir / equity

        try:
            probs, scaled_row, unscaled_row = self._compute_features_and_probs(
                equity_ratio, floating_pnl_pct
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Feature/LSTM error: %s", str(exc))
            return self._hold("feature_error")

        obs = self._build_obs(probs, scaled_row, bar_data, equity_ratio, floating_pnl_pct)

        try:
            action_arr, _ = self._ppo.predict(obs, deterministic=True)
            action = int(action_arr)
        except Exception as exc:  # noqa: BLE001
            log.warning("PPO predict error: %s", str(exc))
            return self._hold("ppo_error")

        cmd_str, direction = _ACTION_MAP[action]

        if action == CLOSE_ALL:
            return {"action": "CLOSE", "lots": 0.0, "sl_pts": 0.0,
                    "mode": self._rm.mode, "reason": "ppo_close"}

        if direction == 0:
            return self._hold("ppo_hold")

        approved, risk_reason = self._rm.check_entry(
            direction=direction,
            spread_pts=spread_pts,
            equity=equity,
            is_news_blackout=is_news,
            now=ts,
        )
        if not approved:
            log.info("Entry rejected: %s", risk_reason)
            return self._hold("risk_%s" % risk_reason)

        confidence = float(obs[3])  # _build_obs stores confidence at index 3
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

    def _compute_features_and_probs(
        self,
        equity_ratio: float,
        floating_pnl_pct: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build 48-feature array and run LSTM.

        Args:
            equity_ratio:      (equity / balance) - 1.0, pre-computed in process_bar
            floating_pnl_pct:  (close - pos_open) * pos_dir / equity, pre-computed

        Returns:
            probs:        shape (3,) [p_flat, p_up, p_down]
            scaled_row:   shape (48,) scaled features for the last bar
            unscaled_row: shape (48,) unscaled features for the last bar
        """
        m15_df = self._buffer_to_df()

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

        features_df = self._engine.compute(m15_df, h1_df, h4_df)
        feat_42 = features_df[FEATURE_NAMES].to_numpy(dtype=np.float64)
        n = len(feat_42)

        regime_4 = self._compute_regime_features(h1_df, n)

        account_2 = np.array([[equity_ratio, floating_pnl_pct]], dtype=np.float64)
        account_tiled = np.tile(account_2, (n, 1))

        full_48 = np.hstack([feat_42, regime_4, account_tiled])
        full_48 = np.nan_to_num(full_48, nan=0.0)
        unscaled_last = full_48[-1].copy()

        scaled = self._scaler.transform(full_48)

        if len(scaled) < self.seq_len:
            raise ValueError(
                "Insufficient bars after feature computation: %d" % len(scaled)
            )
        window = scaled[-self.seq_len:]
        x = torch.tensor(window[np.newaxis], dtype=torch.float32)

        self._lstm.eval()
        with torch.no_grad():
            logits = self._lstm(x)
            probs = torch.softmax(logits, dim=1).squeeze(0).numpy()

        return probs, scaled[-1].astype(np.float32), unscaled_last

    def _compute_regime_features(self, h1_df: pd.DataFrame, n_m15: int) -> np.ndarray:
        """Return shape (n_m15, 4) regime one-hot + confidence.

        Uses the most recent H1 HMM state for all rows (streaming approximation).
        Falls back to trending=1 when HMM unavailable or insufficient H1 data.
        """
        regime_4 = np.zeros((n_m15, 4), dtype=np.float64)
        if self._hmm is None or len(h1_df) < 20:
            regime_4[:, 0] = 1.0  # default: trending
            return regime_4
        try:
            states, confs = self._hmm.predict_with_confidence(h1_df)
            last_state = int(states[-1])
            if not (0 <= last_state <= 2):
                log.warning(
                    "HMM returned invalid state %d -- defaulting to trending", last_state
                )
                regime_4[:, 0] = 1.0
                return regime_4
            last_conf = float(confs[-1])
            regime_4[:, last_state] = 1.0
            regime_4[:, 3] = last_conf
        except Exception as exc:  # noqa: BLE001
            log.warning("HMM predict failed: %s -- defaulting to trending", str(exc))
            regime_4[:, 0] = 1.0
        return regime_4

    def _build_obs(
        self,
        probs: np.ndarray,
        scaled_row: np.ndarray,
        bar_data: dict,
        equity_ratio: float,
        floating_pnl_pct: float,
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

        market = scaled_row[MARKET_FEATURE_INDICES].astype(np.float32)
        regime = scaled_row[REGIME_INDICES].astype(np.float32)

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
        """Extract regime label from unscaled one-hot at REGIME_INDICES[0/1/2]."""
        if float(unscaled_row[REGIME_INDICES[0]]) > 0.5:
            return "trending"
        if float(unscaled_row[REGIME_INDICES[1]]) > 0.5:
            return "ranging"
        if float(unscaled_row[REGIME_INDICES[2]]) > 0.5:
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

    def _is_new_day(self, ts: datetime, prev_ts: datetime) -> bool:
        return prev_ts.date() != ts.date()

    def _is_new_week(self, ts: datetime, prev_ts: datetime) -> bool:
        return prev_ts.isocalendar()[:2] != ts.isocalendar()[:2]  # compare (year, week)
