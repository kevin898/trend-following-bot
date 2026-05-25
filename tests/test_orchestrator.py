# tests/test_orchestrator.py
"""Tests for Orchestrator: warming up, buy action, hold, risk rejection.

All ASCII strings. No Unicode arrows or symbols.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import torch

from src.risk.risk_manager import RiskManager
from src.server.orchestrator import Orchestrator


class _MockLSTM(torch.nn.Module):
    """Returns zero logits -> softmax gives uniform [1/3, 1/3, 1/3]."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], 3)


class _MockPPO:
    """Always returns BUY_FULL (action index for BUY_FULL)."""
    def predict(self, obs: np.ndarray, deterministic: bool = True):
        from src.envs.trading_env import BUY_FULL
        return np.array(BUY_FULL), None


class _MockPPOHold:
    """Always returns HOLD (action index 0)."""
    def predict(self, obs: np.ndarray, deterministic: bool = True):
        from src.envs.trading_env import HOLD
        return np.array(HOLD), None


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
    for i in range(80):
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
    assert result["action"] == "HOLD"
    assert result["reason"].startswith("risk_")


class _MockPPOClose:
    """Always returns CLOSE_ALL action."""
    def predict(self, obs: np.ndarray, deterministic: bool = True):
        from src.envs.trading_env import CLOSE_ALL
        return np.array(CLOSE_ALL), None


def test_close_all_action():
    """PPO CLOSE_ALL -> command action is CLOSE with ppo_close reason."""
    orch = _make_orchestrator(ppo=_MockPPOClose())
    result = None
    for i in range(80):
        result = orch.process_bar(_make_bar(i))
    assert result["action"] == "CLOSE"
    assert result["reason"] == "ppo_close"
    assert result["lots"] == 0.0


def test_position_lifecycle_updates_risk_manager():
    """EA pos_count 0->1->0 triggers on_position_opened and on_position_closed."""
    orch = _make_orchestrator(ppo=_MockPPO())
    # Warmup
    for i in range(60):
        orch.process_bar(_make_bar(i))
    # Signal a position is now open (EA confirmed)
    bar_open = _make_bar(60)
    bar_open["pos_count"] = 1
    bar_open["pos_direction"] = 1
    bar_open["pos_profit"] = 50.0  # winning
    orch.process_bar(bar_open)
    assert orch._rm._open_count == 1
    assert orch._rm._long_count == 1
    # Signal position closed
    bar_close = _make_bar(61)
    bar_close["pos_count"] = 0
    bar_close["pos_direction"] = 0
    bar_close["pos_profit"] = 0.0
    orch.process_bar(bar_close)
    assert orch._rm._open_count == 0
    assert orch._rm._consecutive_losses == 0  # was a win
