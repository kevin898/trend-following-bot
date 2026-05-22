# Phase 5 — PPO RL Agent Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a PPO agent (Stable-Baselines3) on TradingEnv with pre-computed LSTM signals, evaluate it against the rule-based backtester baseline, and save the best model to a versioned PPO registry.

**Architecture:** Champion LSTM infers direction probabilities offline → scaled feature array + probs fed to DummyVecEnv (4 envs, staggered start offsets for trajectory variety) → SB3 PPO trains with EvalCallback checkpointing on the val split → best checkpoint promoted to PPORegistry champion → comparison report printed (PPO vs Backtester baseline). CPU-only: default 500 k timesteps; override with `--timesteps` for longer runs.

**Tech Stack:** stable-baselines3>=2.3.0, gymnasium>=0.29.0, PyTorch CPU, click, numpy, pandas

---

## File Map

| File | Action | Responsibility |
|------|--------|----------------|
| `pyproject.toml` | Modify | Add stable-baselines3 dependency |
| `src/models/ppo_agent.py` | Create | `make_ppo()` factory + `train_ppo()` with EvalCallback + optional extra callbacks |
| `src/models/ppo_registry.py` | Create | Versioned save / load / promote for PPO model.zip |
| `scripts/train_rl.py` | Create | CLI: load data → compute probs → train PPO → evaluate → print report → save |
| `tests/test_ppo_agent.py` | Create | Unit tests for make_ppo, train_ppo, predict |
| `tests/test_ppo_registry.py` | Create | Unit tests for PPORegistry save / load / champion round-trip |

---

### Task 1: SB3 Dependency + PPOAgent

**Files:**
- Modify: `pyproject.toml`
- Create: `src/models/ppo_agent.py`
- Test: `tests/test_ppo_agent.py`

- [ ] **Step 1: Write the failing tests**

```python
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
    """make_ppo() creates a PPO with action_space.n == 6."""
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
    """model.predict() on a zero obs returns action in [0, 5]."""
    vec_env = DummyVecEnv([_env_fn()])
    model = make_ppo(vec_env)
    obs = np.zeros((1, 21), dtype=np.float32)
    action, _ = model.predict(obs, deterministic=True)
    assert 0 <= int(action[0]) <= 5
    vec_env.close()
```

- [ ] **Step 2: Run tests to verify they fail**

```
python -m pytest tests/test_ppo_agent.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'stable_baselines3'`
or `ImportError: cannot import name 'make_ppo' from 'src.models.ppo_agent'`

- [ ] **Step 3: Add SB3 to pyproject.toml and install**

In `pyproject.toml`, add `"stable-baselines3>=2.3.0",` to the `dependencies` list.
Full updated `dependencies` block:

```toml
dependencies = [
    "MetaTrader5>=5.0.45",
    "pandas>=2.2.0",
    "pyarrow>=15.0.0",
    "sqlalchemy>=2.0.30",
    "pydantic>=2.7.0",
    "pydantic-settings>=2.3.0",
    "pyyaml>=6.0.1",
    "loguru>=0.7.2",
    "click>=8.1.7",
    "pandas-ta>=0.3.14b0",
    "hmmlearn>=0.3.0",
    "scikit-learn>=1.3.0",
    "numpy>=1.26.0",
    "torch>=2.2.0",
    "torchmetrics>=1.0.0",
    "gymnasium>=0.29.0",
    "stable-baselines3>=2.3.0",
]
```

Install:
```
pip install "stable-baselines3>=2.3.0"
```

Expected: `Successfully installed stable-baselines3-2.x.x ...`

- [ ] **Step 4: Create src/models/ppo_agent.py**

```python
# src/models/ppo_agent.py
"""PPO agent factory and training utilities.

Wraps Stable-Baselines3 PPO with spec-recommended hyperparameters (section 5.3)
and an EvalCallback that checkpoints the best model on a validation environment.

ASCII-only strings -- no Unicode arrows or symbols (Windows UnicodeEncodeError prevention).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
from stable_baselines3.common.vec_env import VecEnv

from src.utils.logging import get_logger

log = get_logger(__name__)

# Spec section 5.3: network architecture
_DEFAULT_POLICY_KWARGS: dict = {"net_arch": [128, 128]}


def make_ppo(
    vec_env: VecEnv,
    learning_rate: float = 3e-4,
    n_steps: int = 2048,
    batch_size: int = 64,
    n_epochs: int = 10,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    clip_range: float = 0.2,
    ent_coef: float = 0.01,
) -> PPO:
    """Create a PPO model with spec-recommended hyperparameters.

    Args:
        vec_env:       training VecEnv (DummyVecEnv of TradingEnv instances)
        learning_rate: Adam learning rate
        n_steps:       steps collected per env per update rollout
        batch_size:    minibatch size for gradient updates
        n_epochs:      number of gradient update epochs per rollout
        gamma:         discount factor
        gae_lambda:    GAE lambda for advantage estimation
        clip_range:    PPO clipping range
        ent_coef:      entropy bonus coefficient (encourages exploration)

    Returns:
        Configured PPO instance (not yet trained).
    """
    return PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        policy_kwargs=_DEFAULT_POLICY_KWARGS,
        verbose=1,
    )


def train_ppo(
    vec_env: VecEnv,
    eval_env: VecEnv,
    total_timesteps: int = 500_000,
    eval_freq: int = 10_000,
    best_model_path: str | Path = "data/models/ppo_best",
    learning_rate: float = 3e-4,
    extra_callbacks: list[BaseCallback] | None = None,
) -> tuple[PPO, dict]:
    """Train PPO and return the best checkpoint selected by EvalCallback.

    EvalCallback evaluates on eval_env every eval_freq total timesteps and
    saves best_model.zip (highest mean episode reward) to best_model_path/.

    Args:
        vec_env:           training VecEnv (n_envs parallel TradingEnvs)
        eval_env:          evaluation VecEnv (single env, val split)
        total_timesteps:   total training steps (all envs combined)
        eval_freq:         evaluate every this many TOTAL timesteps
        best_model_path:   directory to save best_model.zip + evaluations.npz
        learning_rate:     PPO learning rate
        extra_callbacks:   additional SB3 callbacks merged alongside EvalCallback

    Returns:
        (best_model, eval_results) where eval_results has 'mean_reward' and
        'std_reward' from the last evaluation checkpoint.
    """
    best_model_path = Path(best_model_path)
    best_model_path.mkdir(parents=True, exist_ok=True)

    model = make_ppo(vec_env, learning_rate=learning_rate)

    # EvalCallback.eval_freq is per-env steps; convert total freq to per-env.
    per_env_eval_freq = max(eval_freq // vec_env.num_envs, 1)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(best_model_path),
        log_path=str(best_model_path),
        eval_freq=per_env_eval_freq,
        n_eval_episodes=1,
        deterministic=True,
        render=False,
    )

    all_callbacks: list[BaseCallback] = [eval_callback]
    if extra_callbacks:
        all_callbacks.extend(extra_callbacks)

    log.info(
        f"PPO training: {total_timesteps:,} timesteps | "
        f"n_envs={vec_env.num_envs} | eval_freq={eval_freq:,}"
    )
    model.learn(total_timesteps=total_timesteps, callback=CallbackList(all_callbacks))

    # Load the best checkpoint saved by EvalCallback
    best_zip = best_model_path / "best_model.zip"
    if best_zip.exists():
        best_model = PPO.load(str(best_zip), env=vec_env)
        log.info(f"Best model loaded from {best_zip}")
    else:
        best_model = model
        log.warning("No best_model.zip found; using final model weights")

    # Parse evaluation statistics written by EvalCallback to evaluations.npz
    eval_results: dict = {"mean_reward": 0.0, "std_reward": 0.0}
    eval_npz = best_model_path / "evaluations.npz"
    if eval_npz.exists():
        data = np.load(eval_npz)
        if len(data["results"]) > 0:
            last_rewards = data["results"][-1]
            eval_results["mean_reward"] = float(np.mean(last_rewards))
            eval_results["std_reward"] = float(np.std(last_rewards))

    log.info(
        f"Training complete | best mean_reward={eval_results['mean_reward']:.4f}"
    )
    return best_model, eval_results
```

- [ ] **Step 5: Run tests to verify they pass**

```
python -m pytest tests/test_ppo_agent.py -v
```

Expected:
```
tests/test_ppo_agent.py::test_make_ppo_returns_ppo_instance PASSED
tests/test_ppo_agent.py::test_train_ppo_returns_model_and_eval_dict PASSED
tests/test_ppo_agent.py::test_ppo_predict_valid_action PASSED
3 passed
```

- [ ] **Step 6: Commit**

Use PowerShell here-string for the commit message:

```powershell
git add pyproject.toml src/models/ppo_agent.py tests/test_ppo_agent.py
git commit -m @'
feat(rl): add PPO agent factory and training utilities with SB3

make_ppo() creates a PPO with spec section 5.3 hyperparameters
(net_arch=[128,128], lr=3e-4, n_steps=2048, ent_coef=0.01).
train_ppo() wraps model.learn() with EvalCallback that checkpoints
the best model on the validation environment and supports injecting
extra callbacks (e.g. action distribution monitor).

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
'@
```

---

### Task 2: PPO Registry

**Files:**
- Create: `src/models/ppo_registry.py`
- Test: `tests/test_ppo_registry.py`

- [ ] **Step 1: Write the failing tests**

```python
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
    """promote_champion() then load_champion() round-trips the model."""
    vec_env = DummyVecEnv([_env_fn()])
    model = make_ppo(vec_env)
    registry = PPORegistry(tmp_path / "ppo_registry")
    version_dir = registry.save(model, total_timesteps=256, eval_metrics={})
    registry.promote_champion(version_dir)
    loaded_model, metadata = registry.load_champion()
    assert loaded_model is not None
    assert registry.get_champion_dir() == version_dir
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
```

- [ ] **Step 2: Run tests to verify they fail**

```
python -m pytest tests/test_ppo_registry.py -v
```

Expected: FAIL with `ImportError: cannot import name 'PPORegistry' from 'src.models.ppo_registry'`

- [ ] **Step 3: Create src/models/ppo_registry.py**

```python
# src/models/ppo_registry.py
"""Versioned registry for PPO models (Stable-Baselines3).

Directory layout:
    registry_dir/
      ppo_v1_20260522_120000/
        model.zip         -- SB3 PPO saved model (via model.save())
        metadata.json     -- version, train_date, total_timesteps, eval_metrics
      champion.json       -- {"version_dir": "<absolute path>"}

ASCII-only strings -- no Unicode arrows or symbols (Windows UnicodeEncodeError prevention).
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from stable_baselines3 import PPO

from src.utils.logging import get_logger

log = get_logger(__name__)


class PPORegistry:
    """Save and load versioned PPO models with metadata.

    Args:
        registry_dir: root directory for all PPO version subdirectories
    """

    def __init__(self, registry_dir: str | Path) -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self._champion_file = self.registry_dir / "champion.json"

    def save(
        self,
        model: PPO,
        total_timesteps: int,
        eval_metrics: dict,
        version_tag: str | None = None,
    ) -> Path:
        """Save a PPO model and its training metadata to a new version directory.

        Args:
            model:            trained SB3 PPO instance
            total_timesteps:  number of timesteps the model was trained for
            eval_metrics:     eval results dict, e.g. {"mean_reward": 0.05}
            version_tag:      optional label inserted into the directory name

        Returns:
            Path to the newly created version directory.
        """
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        tag = f"_{version_tag}" if version_tag else ""
        version_name = f"ppo{tag}_{ts}"
        version_dir = self.registry_dir / version_name
        version_dir.mkdir(parents=True, exist_ok=True)

        # SB3 model.save() appends .zip automatically when given a stem path
        model.save(str(version_dir / "model"))

        metadata: dict = {
            "version": version_name,
            "train_date": ts,
            "total_timesteps": total_timesteps,
            "eval_metrics": eval_metrics,
        }
        (version_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
        log.info(f"PPO model saved to {version_dir}")
        return version_dir

    def load(self, version_dir: str | Path) -> tuple[PPO, dict]:
        """Load a PPO model and its metadata from a version directory.

        The returned model has no env attached -- suitable for inference.
        Re-attach an env via model.set_env() to continue training.

        Returns:
            (model, metadata)
        """
        version_dir = Path(version_dir)
        metadata = json.loads((version_dir / "metadata.json").read_text())
        # PPO.load() may warn about missing env -- harmless for inference
        model = PPO.load(str(version_dir / "model.zip"), print_system_info=False)
        log.info(f"PPO model loaded from {version_dir}")
        return model, metadata

    def promote_champion(self, version_dir: str | Path) -> None:
        """Mark a version directory as the current PPO champion."""
        version_dir = Path(version_dir)
        self._champion_file.write_text(
            json.dumps({"version_dir": str(version_dir)}, indent=2)
        )
        log.info(f"PPO champion promoted: {version_dir.name}")

    def get_champion_dir(self) -> Path | None:
        """Return the champion version directory, or None if no champion set."""
        if not self._champion_file.exists():
            return None
        data = json.loads(self._champion_file.read_text())
        return Path(data["version_dir"])

    def load_champion(self) -> tuple[PPO, dict]:
        """Load the current PPO champion model.

        Raises:
            RuntimeError: if no champion has been promoted yet.
        """
        champ_dir = self.get_champion_dir()
        if champ_dir is None:
            raise RuntimeError(
                "No PPO champion set. Call promote_champion() first."
            )
        return self.load(champ_dir)
```

- [ ] **Step 4: Run tests to verify they pass**

```
python -m pytest tests/test_ppo_registry.py -v
```

Expected:
```
tests/test_ppo_registry.py::test_save_creates_model_zip_and_metadata PASSED
tests/test_ppo_registry.py::test_load_returns_correct_metadata PASSED
tests/test_ppo_registry.py::test_promote_and_load_champion PASSED
tests/test_ppo_registry.py::test_get_champion_dir_returns_none_when_no_champion PASSED
tests/test_ppo_registry.py::test_load_champion_raises_when_no_champion PASSED
5 passed
```

- [ ] **Step 5: Commit**

```powershell
git add src/models/ppo_registry.py tests/test_ppo_registry.py
git commit -m @'
feat(rl): add PPORegistry for versioned PPO model save/load/promote

Mirrors ModelRegistry design: versioned subdirs with model.zip +
metadata.json, champion.json pointer, promote_champion()/load_champion()
API. version_tag parameter allows labelling runs (e.g. "v1", "tuned").

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
'@
```

---

### Task 3: train_rl.py CLI

**Files:**
- Create: `scripts/train_rl.py`

- [ ] **Step 1: Create scripts/train_rl.py**

```python
# scripts/train_rl.py
"""Train PPO RL agent on TradingEnv using pre-computed LSTM signals.

Usage:
    python scripts/train_rl.py
    python scripts/train_rl.py --timesteps 2000000 --n-envs 4
    python scripts/train_rl.py --version-tag v1

Output:
    Console training log + PPO vs Backtester comparison report +
    model saved to data/models/ppo_registry/ppo_<tag>_<timestamp>/

CPU note: default 500k timesteps takes approx 1-2h on CPU.
For a full production run use --timesteps 2000000, or train on
a cloud GPU (see spec section 16) and download model.zip.

ASCII-only strings -- no Unicode arrows or symbols (Windows UnicodeEncodeError prevention).
"""
from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np
import pandas as pd
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from src.backtest.backtester import Backtester
from src.backtest.metrics import compute_metrics
from src.envs.trading_env import TradingEnv
from src.features.feature_engine import FEATURE_NAMES
from src.models.model_registry import ModelRegistry
from src.models.ppo_agent import train_ppo
from src.models.ppo_registry import PPORegistry
from src.utils.logging import get_logger, setup_logging

log = get_logger(__name__)

# Feature columns layout (must match build_features.py)
_REGIME_COLS = ["regime_trending", "regime_ranging", "regime_volatile", "regime_confidence"]
_ACCOUNT_COLS = ["account_equity_ratio", "account_floating_pnl"]


# ---------------------------------------------------------------------------
# LSTM inference helper (mirrors run_backtest.py._compute_probs)
# ---------------------------------------------------------------------------

def _compute_lstm_probs(
    model: torch.nn.Module,
    scaler: object,
    feature_array: np.ndarray,
    seq_len: int = 60,
    batch_size: int = 512,
) -> np.ndarray:
    """Run LSTM inference over all bars. Returns probs shape (n, 3) float32.

    Bars with fewer than seq_len history receive uniform probs [1/3, 1/3, 1/3].
    """
    n = len(feature_array)
    probs = np.full((n, 3), 1.0 / 3.0, dtype=np.float32)
    scaled = scaler.transform(feature_array)
    windows: list = []
    indices: list = []
    for i in range(seq_len - 1, n):
        windows.append(scaled[i - seq_len + 1: i + 1])
        indices.append(i)
    if not windows:
        log.warning(f"Not enough bars for LSTM inference (need >= {seq_len})")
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
    log.info(f"LSTM inference: {len(windows)} windows over {n} bars")
    return probs


# ---------------------------------------------------------------------------
# Episode runner -- used for PPO evaluation on a single TradingEnv
# ---------------------------------------------------------------------------

def _run_episode(
    ppo_model,
    env: TradingEnv,
) -> tuple[list, np.ndarray]:
    """Run one full episode with PPO in deterministic mode.

    Returns:
        (closed_trades, equity_curve) where equity_curve shape is
        (n_bars + 1,): equity_curve[0] = initial_equity, subsequent
        values come from info["equity"] after each step.
    """
    obs, _ = env.reset()
    equities = [float(env.initial_equity)]
    terminated = False
    while not terminated:
        action, _ = ppo_model.predict(obs.reshape(1, -1), deterministic=True)
        obs, _, terminated, _, info = env.step(int(action[0]))
        equities.append(float(info["equity"]))
    return env._closed_trades, np.array(equities, dtype=np.float64)


# ---------------------------------------------------------------------------
# Action distribution monitor callback (spec section 5.4)
# ---------------------------------------------------------------------------

class _ActionMonitorCallback(BaseCallback):
    """Log action distribution every log_freq total timesteps.

    Warns if HOLD (action 0) fraction exceeds warn_threshold (spec: 95%).
    """

    def __init__(
        self,
        log_freq: int = 100_000,
        warn_threshold: float = 0.95,
        n_actions: int = 6,
    ) -> None:
        super().__init__(verbose=0)
        self._log_freq = log_freq
        self._warn_threshold = warn_threshold
        self._counts = np.zeros(n_actions, dtype=np.int64)
        self._last_log_at = 0

    def _on_step(self) -> bool:
        actions = self.locals.get("actions")
        if actions is not None:
            for a in np.asarray(actions).flat:
                self._counts[int(a)] += 1

        total = int(self.num_timesteps)
        if total - self._last_log_at >= self._log_freq and self._counts.sum() > 0:
            self._last_log_at = total
            n = self._counts.sum()
            hold_frac = self._counts[0] / n
            dist = " | ".join(
                f"{i}:{c / n * 100:.1f}%"
                for i, c in enumerate(self._counts)
            )
            log.info(f"[{total:,} steps] Action dist: {dist}")
            if hold_frac > self._warn_threshold:
                log.warning(
                    f"HOLD fraction {hold_frac:.1%} exceeds {self._warn_threshold:.0%}"
                    " -- agent not exploring; check confidence_threshold in TradingEnv"
                )
        return True


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def _slice_split(
    df: pd.DataFrame,
    split: str,
    train_end: int,
    val_end: int,
) -> pd.DataFrame:
    n = len(df)
    slices = {
        "train": (0, train_end),
        "val": (train_end, val_end),
        "test": (val_end, n),
    }
    lo, hi = slices[split]
    return df.iloc[lo:hi].reset_index(drop=True)


def _extract_arrays(
    df_split: pd.DataFrame,
    feat_cols: list[str],
) -> tuple:
    """Extract numpy arrays needed by TradingEnv and Backtester."""
    feature_array = df_split[feat_cols].to_numpy(dtype=np.float64)
    close = df_split["close"].to_numpy(dtype=np.float64)
    high = df_split["high"].to_numpy(dtype=np.float64)
    low = df_split["low"].to_numpy(dtype=np.float64)
    if "atr_14" in df_split.columns:
        atr = df_split["atr_14"].to_numpy(dtype=np.float64)
    else:
        atr = df_split["atr_14_norm"].to_numpy(dtype=np.float64) * close
    timestamps = pd.to_datetime(df_split["timestamp"])
    hours_utc = timestamps.dt.hour.to_numpy(dtype=np.int32)
    return feature_array, close, high, low, atr, hours_utc


def _make_env_factory(
    scaled_features: np.ndarray,
    probs: np.ndarray,
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    atr: np.ndarray,
    hours_utc: np.ndarray,
    initial_equity: float,
    offset: int = 0,
):
    """Return a zero-argument callable that creates a TradingEnv starting at offset.

    Uses default-argument binding to capture array references and offset value
    at definition time (avoids Python late-binding closure issues in loops).
    """
    def _make(
        sf=scaled_features,
        pr=probs,
        cl=close,
        hi=high,
        lo=low,
        at=atr,
        hu=hours_utc,
        eq=initial_equity,
        off=offset,
    ) -> TradingEnv:
        return TradingEnv(
            features=sf[off:].astype(np.float32),
            probs=pr[off:],
            close=cl[off:],
            high=hi[off:],
            low=lo[off:],
            atr=at[off:],
            hours_utc=hu[off:],
            initial_equity=eq,
        )
    return _make


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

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
    "--lstm-registry",
    default="data/models/registry",
    show_default=True,
    type=click.Path(),
    help="LSTM model registry directory",
)
@click.option(
    "--ppo-registry-dir",
    default="data/models/ppo_registry",
    show_default=True,
    type=click.Path(),
    help="PPO model registry directory",
)
@click.option(
    "--train-split",
    default="train",
    type=click.Choice(["train", "val"]),
    show_default=True,
    help="Data split used for PPO training (train or val)",
)
@click.option(
    "--eval-split",
    default="val",
    type=click.Choice(["val", "test"]),
    show_default=True,
    help="Data split used for EvalCallback and final evaluation",
)
@click.option(
    "--timesteps",
    default=500_000,
    show_default=True,
    type=int,
    help="Total PPO training timesteps (all envs combined)",
)
@click.option(
    "--n-envs",
    default=4,
    show_default=True,
    type=int,
    help="Number of parallel TradingEnv instances in DummyVecEnv",
)
@click.option(
    "--seq-len",
    default=60,
    show_default=True,
    type=int,
    help="LSTM window length (must match training seq_len)",
)
@click.option(
    "--initial-equity",
    default=10_000.0,
    show_default=True,
    type=float,
    help="Starting equity in USD",
)
@click.option(
    "--version-tag",
    default=None,
    show_default=True,
    type=str,
    help="Optional short label for the saved PPO version (e.g. v1)",
)
def cli(
    parquet: str,
    split_info: str,
    lstm_registry: str,
    ppo_registry_dir: str,
    train_split: str,
    eval_split: str,
    timesteps: int,
    n_envs: int,
    seq_len: int,
    initial_equity: float,
    version_tag: str | None,
) -> None:
    """Train PPO RL agent and print PPO vs Backtester comparison report."""
    setup_logging()

    # 1. Load champion LSTM
    log.info("Loading champion LSTM model...")
    lstm_reg = ModelRegistry(lstm_registry)
    lstm_model, scaler, lstm_meta = lstm_reg.load_champion()
    log.info(
        f"Champion LSTM: {lstm_meta['version']} | "
        f"val_f1_macro={lstm_meta['metrics'].get('val_f1_macro', 0):.4f}"
    )

    # 2. Load parquet + split boundaries
    log.info(f"Loading features from {parquet}...")
    df = pd.read_parquet(parquet)
    with open(split_info) as f:
        info = json.load(f)
    train_end = int(info["train_end_idx"])
    val_end = int(info["val_end_idx"])
    feat_cols = FEATURE_NAMES + _REGIME_COLS + _ACCOUNT_COLS

    # 3. Prepare train split arrays
    df_train = _slice_split(df, train_split, train_end, val_end)
    feat_tr, close_tr, high_tr, low_tr, atr_tr, hours_tr = _extract_arrays(
        df_train, feat_cols
    )
    log.info(f"Train split '{train_split}': {len(df_train)} bars")
    log.info("Running LSTM inference on train split...")
    probs_tr = _compute_lstm_probs(lstm_model, scaler, feat_tr, seq_len=seq_len)
    scaled_tr = scaler.transform(feat_tr)

    # 4. Prepare eval split arrays
    df_eval = _slice_split(df, eval_split, train_end, val_end)
    feat_ev, close_ev, high_ev, low_ev, atr_ev, hours_ev = _extract_arrays(
        df_eval, feat_cols
    )
    log.info(f"Eval split '{eval_split}': {len(df_eval)} bars")
    log.info("Running LSTM inference on eval split...")
    probs_ev = _compute_lstm_probs(lstm_model, scaler, feat_ev, seq_len=seq_len)
    scaled_ev = scaler.transform(feat_ev)

    # 5. Build training VecEnv (n_envs with staggered start offsets)
    n_train = len(df_train)
    offset_step = max(n_train // n_envs, 1)
    env_fns = [
        _make_env_factory(
            scaled_tr, probs_tr, close_tr, high_tr, low_tr, atr_tr, hours_tr,
            initial_equity, offset=i * offset_step,
        )
        for i in range(n_envs)
    ]
    vec_env = DummyVecEnv(env_fns)

    # 6. Build single eval VecEnv (val/test split, no offset)
    eval_vec = DummyVecEnv([
        _make_env_factory(
            scaled_ev, probs_ev, close_ev, high_ev, low_ev, atr_ev, hours_ev,
            initial_equity,
        )
    ])

    # 7. Train PPO
    best_model_path = Path("data/models/ppo_best")
    action_monitor = _ActionMonitorCallback(
        log_freq=max(timesteps // 10, 10_000),
    )
    log.info(f"Starting PPO training ({timesteps:,} timesteps, {n_envs} envs)...")
    ppo_model, eval_results = train_ppo(
        vec_env,
        eval_vec,
        total_timesteps=timesteps,
        eval_freq=max(timesteps // 50, 1_000),
        best_model_path=best_model_path,
        extra_callbacks=[action_monitor],
    )
    vec_env.close()
    eval_vec.close()

    # 8. Evaluate PPO on eval split (single-env episode)
    log.info(f"Evaluating PPO on '{eval_split}' split...")
    eval_env_single = TradingEnv(
        features=scaled_ev.astype(np.float32),
        probs=probs_ev,
        close=close_ev,
        high=high_ev,
        low=low_ev,
        atr=atr_ev,
        hours_utc=hours_ev,
        initial_equity=initial_equity,
    )
    ppo_trades, ppo_equity = _run_episode(ppo_model, eval_env_single)
    ppo_m = compute_metrics(ppo_trades, ppo_equity)

    # 9. Backtester baseline on same eval split
    log.info(f"Running Backtester baseline on '{eval_split}' split...")
    bt = Backtester(initial_equity=initial_equity)
    bt_result = bt.run(close_ev, high_ev, low_ev, atr_ev, probs_ev, hours_ev)
    bt_m = bt_result.metrics

    # 10. Print comparison report
    print("\n" + "=" * 68)
    print(f"PPO TRAINING COMPLETE | {timesteps:,} steps | {n_envs} envs")
    print(f"Eval split: {eval_split.upper()} | Bars: {len(df_eval)}")
    print(f"EvalCallback best mean_reward: {eval_results['mean_reward']:.4f}")
    print("=" * 68)
    print(f"  {'Metric':<22} {'PPO Agent':>14} {'Backtester':>14}")
    print("  " + "-" * 52)
    rows = [
        ("total_trades",      "Total trades",      "d"),
        ("win_rate",          "Win rate",           "pct"),
        ("profit_factor",     "Profit factor",      "f2"),
        ("total_return_pct",  "Total return %",     "f2"),
        ("annual_return_pct", "Annual return %",    "f2"),
        ("sharpe_ratio",      "Sharpe ratio",       "f2"),
        ("sortino_ratio",     "Sortino ratio",      "f2"),
        ("max_drawdown_pct",  "Max drawdown %",     "f2"),
        ("calmar_ratio",      "Calmar ratio",       "f2"),
        ("avg_pnl_pct",       "Avg PnL/trade %",    "f4"),
        ("avg_hold_bars",     "Avg hold bars",      "f1"),
    ]
    for key, label, fmt in rows:
        pv = ppo_m.get(key, 0)
        bv = bt_m.get(key, 0)
        if fmt == "d":
            print(f"  {label:<22} {int(pv):>14d} {int(bv):>14d}")
        elif fmt == "pct":
            print(f"  {label:<22} {pv * 100:>13.1f}% {bv * 100:>13.1f}%")
        elif fmt == "f1":
            print(f"  {label:<22} {pv:>14.1f} {bv:>14.1f}")
        elif fmt == "f4":
            print(f"  {label:<22} {pv:>14.4f} {bv:>14.4f}")
        else:
            print(f"  {label:<22} {pv:>14.2f} {bv:>14.2f}")
    print("=" * 68)

    # 11. Save PPO to registry and promote as champion
    ppo_reg = PPORegistry(ppo_registry_dir)
    version_dir = ppo_reg.save(
        ppo_model,
        total_timesteps=timesteps,
        eval_metrics={
            "mean_reward": eval_results["mean_reward"],
            "std_reward": eval_results["std_reward"],
            "ppo_total_return_pct": float(ppo_m.get("total_return_pct", 0.0)),
            "ppo_sharpe_ratio": float(ppo_m.get("sharpe_ratio", 0.0)),
            "bt_total_return_pct": float(bt_m.get("total_return_pct", 0.0)),
            "bt_sharpe_ratio": float(bt_m.get("sharpe_ratio", 0.0)),
        },
        version_tag=version_tag,
    )
    ppo_reg.promote_champion(version_dir)
    log.info(f"PPO champion saved and promoted: {version_dir}")


if __name__ == "__main__":
    cli()
```

- [ ] **Step 2: Verify the script imports cleanly**

```
python -c "import scripts.train_rl"
```

Expected: no output (clean import, no errors)

- [ ] **Step 3: Verify CLI help text renders**

```
python scripts/train_rl.py --help
```

Expected output (abbreviated):
```
Usage: train_rl.py [OPTIONS]

  Train PPO RL agent and print PPO vs Backtester comparison report.

Options:
  --parquet PATH          Features parquet file  [default: data/processed/...]
  --timesteps INTEGER     Total PPO training timesteps  [default: 500000]
  --n-envs INTEGER        Number of parallel TradingEnv instances  [default: 4]
  ...
  --help                  Show this message and exit.
```

- [ ] **Step 4: Commit**

```powershell
git add scripts/train_rl.py
git commit -m @'
feat(rl): add train_rl.py CLI for PPO training and evaluation

Loads champion LSTM for offline inference, builds DummyVecEnv with
n_envs staggered start offsets, trains PPO via train_ppo() with
EvalCallback + ActionMonitorCallback, evaluates on eval split, and
prints PPO vs Backtester comparison report. Saves best model to
PPORegistry and promotes as champion.

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>
'@
```

---

### Task 4: Final verification + tag phase5-complete

**Files:** none new

- [ ] **Step 1: Run full test suite**

```
python -m pytest tests/ -v
```

Expected: all existing 15 tests + new 8 tests = **23 passed**

```
tests/test_backtester.py::...         PASSED  (5 tests)
tests/test_backtest_metrics.py::...   PASSED  (5 tests)
tests/test_trading_env.py::...        PASSED  (5 tests)
tests/test_ppo_agent.py::...          PASSED  (3 tests)
tests/test_ppo_registry.py::...       PASSED  (5 tests)
23 passed
```

- [ ] **Step 2: Tag phase5-complete**

```powershell
git tag phase5-complete
git tag
```

Expected: `phase5-complete` appears in the tag list.

---

## Self-Review

**Spec coverage check:**

| Spec requirement | Covered by |
|-----------------|------------|
| PPO with MlpPolicy, net_arch=[128,128] | `make_ppo()` in ppo_agent.py |
| lr=3e-4, n_steps=2048, batch=64, n_epochs=10, gamma=0.99, gae=0.95, clip=0.2, ent=0.01 | `make_ppo()` defaults |
| 8 parallel envs (spec says 8; plan uses 4 default, configurable via --n-envs) | `DummyVecEnv` in train_rl.py |
| Monitor action distribution every 100k steps; alert if HOLD > 95% | `_ActionMonitorCallback` |
| Total timesteps 5M (spec for GPU); plan defaults to 500k CPU, override via --timesteps | `--timesteps` CLI option |
| EvalCallback on val split | `EvalCallback` in `train_ppo()` |
| Versioned model save + champion pointer | `PPORegistry` |
| Comparison vs backtester baseline | PPO vs Backtester report in `train_rl.py` |

**Notes on intentional scope reductions (YAGNI):**
- Curriculum learning (trending-first): not implemented; variety achieved through staggered start offsets + natural episode resets. Can be added in Phase 6 if metrics show it's needed.
- Spec says "8 parallel envs" but default is 4 (CPU perf; user can pass `--n-envs 8`).
- 5M timesteps is spec target for GPU training; default 500k for CPU. User overrides via `--timesteps`.

**Placeholder scan:** No TBDs, no "add error handling" stubs, all code blocks are complete.

**Type consistency:** `train_ppo()` returns `tuple[PPO, dict]` used correctly in both test and train_rl.py. `PPORegistry.save()` returns `Path` used correctly in train_rl.py. `_run_episode()` returns `(list[Trade], np.ndarray)` matching `compute_metrics()` signature.
