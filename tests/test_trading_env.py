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
