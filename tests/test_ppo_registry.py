# tests/test_ppo_registry.py
"""Tests for PPORegistry: save, load, promote_champion, load_champion."""
from __future__ import annotations

import numpy as np
import pytest
from stable_baselines3.common.vec_env import DummyVecEnv

from src.envs.trading_env import TradingEnv
from src.models.ppo_agent import make_ppo
from src.models.ppo_registry import PPORegistry


def _env_fn():
    """Return a callable that creates a minimal TradingEnv."""
    def _make() -> TradingEnv:
        n = 100
        rng = np.random.default_rng(0)
        close = np.linspace(2000.0, 2100.0, n)
        features = rng.standard_normal((n, 48)).astype(np.float32)
        features[:, 42] = 1.0
        features[:, 43] = 0.0
        features[:, 44] = 0.0
        probs = np.column_stack([
            np.full(n, 0.10),
            np.full(n, 0.80),
            np.full(n, 0.10),
        ]).astype(np.float32)
        return TradingEnv(
            features=features,
            probs=probs,
            close=close,
            high=close + 5.0,
            low=close - 5.0,
            atr=np.full(n, 15.0),
            hours_utc=np.full(n, 10, dtype=np.int32),
        )
    return _make


def test_save_creates_model_zip_and_metadata(tmp_path):
    """save() writes model.zip and metadata.json inside a versioned subdir."""
    vec_env = DummyVecEnv([_env_fn()])
    model = make_ppo(vec_env)
    registry = PPORegistry(tmp_path / "ppo_registry")
    version_dir = registry.save(
        model,
        total_timesteps=256,
        eval_metrics={"mean_reward": 0.05},
    )
    assert (version_dir / "model.zip").exists()
    assert (version_dir / "metadata.json").exists()
    vec_env.close()


def test_load_returns_correct_metadata(tmp_path):
    """load() deserialises metadata preserving timesteps and eval_metrics."""
    vec_env = DummyVecEnv([_env_fn()])
    model = make_ppo(vec_env)
    registry = PPORegistry(tmp_path / "ppo_registry")
    version_dir = registry.save(
        model,
        total_timesteps=512,
        eval_metrics={"mean_reward": 0.10},
    )
    loaded_model, metadata = registry.load(version_dir)
    assert metadata["total_timesteps"] == 512
    assert metadata["eval_metrics"]["mean_reward"] == pytest.approx(0.10)
    vec_env.close()


def test_promote_and_load_champion(tmp_path):
    """promote_champion() then load_champion() round-trips the model and produces valid predictions."""
    vec_env = DummyVecEnv([_env_fn()])
    model = make_ppo(vec_env)
    registry = PPORegistry(tmp_path / "ppo_registry")
    version_dir = registry.save(model, total_timesteps=256, eval_metrics={})
    registry.promote_champion(version_dir)
    loaded_model, metadata = registry.load_champion()
    assert registry.get_champion_dir() == version_dir
    # Verify the loaded model is functional by running a prediction
    obs = vec_env.reset()
    action, _ = loaded_model.predict(obs, deterministic=True)
    assert action.shape == (1,)
    assert 0 <= int(action[0]) <= 5
    vec_env.close()


def test_get_champion_dir_returns_none_when_no_champion(tmp_path):
    """get_champion_dir() returns None before any promotion."""
    registry = PPORegistry(tmp_path / "ppo_registry")
    assert registry.get_champion_dir() is None


def test_load_champion_raises_when_no_champion(tmp_path):
    """load_champion() raises RuntimeError when champion.json does not exist."""
    registry = PPORegistry(tmp_path / "ppo_registry")
    with pytest.raises(RuntimeError, match="No PPO champion"):
        registry.load_champion()
