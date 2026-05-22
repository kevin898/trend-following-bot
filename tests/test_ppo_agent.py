# tests/test_ppo_agent.py
"""Tests for PPOAgent utilities: make_ppo, train_ppo, predict."""
from __future__ import annotations

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from src.envs.trading_env import TradingEnv
from src.models.ppo_agent import make_ppo, train_ppo


def _env_fn(n: int = 200, seed: int = 0):
    """Return a callable that creates a fresh TradingEnv (for DummyVecEnv)."""
    def _make() -> TradingEnv:
        rng = np.random.default_rng(seed)
        close = np.linspace(2000.0, 2100.0, n)
        high = close + 5.0
        low = close - 5.0
        atr = np.full(n, 15.0)
        hours_utc = np.full(n, 10, dtype=np.int32)
        features = rng.standard_normal((n, 48)).astype(np.float32)
        features[:, 42] = 1.0   # regime_trending one-hot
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
        )
    return _make


def test_make_ppo_returns_ppo_instance():
    """make_ppo(vec_env) creates a PPO with action_space.n == 6."""
    vec_env = DummyVecEnv([_env_fn()])
    model = make_ppo(vec_env)
    assert isinstance(model, PPO)
    assert model.action_space.n == 6
    vec_env.close()


def test_train_ppo_returns_model_and_eval_dict(tmp_path):
    """train_ppo() runs to completion and returns (PPO, dict with mean_reward)."""
    vec_env = DummyVecEnv([_env_fn(200)])
    eval_vec = DummyVecEnv([_env_fn(200, seed=1)])
    model, results = train_ppo(
        vec_env,
        eval_vec,
        total_timesteps=512,
        eval_freq=256,
        best_model_path=str(tmp_path / "best"),
    )
    assert isinstance(model, PPO)
    assert "mean_reward" in results
    assert isinstance(results["mean_reward"], float)
    vec_env.close()
    eval_vec.close()


def test_ppo_predict_valid_action():
    """model.predict() on a real env observation returns action in [0, 5]."""
    vec_env = DummyVecEnv([_env_fn()])
    model = make_ppo(vec_env)
    obs = vec_env.reset()          # shape (1, 21) from actual env
    action, _ = model.predict(obs, deterministic=True)
    assert 0 <= int(action[0]) <= 5
    vec_env.close()
