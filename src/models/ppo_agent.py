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
    verbose: int = 0,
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
        verbose:       SB3 verbosity level (0=silent, 1=info); default 0 for
                       test-friendliness; pass 1 explicitly for real training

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
        policy_kwargs=dict(_DEFAULT_POLICY_KWARGS),
        verbose=verbose,
    )


def train_ppo(
    vec_env: VecEnv,
    eval_env: VecEnv,
    total_timesteps: int = 500_000,
    eval_freq: int = 10_000,
    best_model_path: str | Path = "data/models/ppo_best",
    learning_rate: float = 3e-4,
    verbose: int = 0,
    extra_callbacks: list[BaseCallback] | None = None,
) -> tuple[PPO, dict]:
    """Train PPO and return the best checkpoint selected by EvalCallback.

    EvalCallback evaluates on eval_env every eval_freq total timesteps and
    saves best_model.zip (highest mean episode reward) to best_model_path/.

    Args:
        vec_env:           training VecEnv (n_envs parallel TradingEnvs)
        eval_env:          evaluation VecEnv (single env, val split)
        total_timesteps:   total training steps (all envs combined)
        eval_freq:         evaluate every this many TOTAL timesteps;
                           internally divided by vec_env.num_envs to get
                           the per-env step count EvalCallback expects
        best_model_path:   directory to save best_model.zip + evaluations.npz
        learning_rate:     PPO learning rate
        verbose:           SB3 verbosity level (0=silent, 1=info)
        extra_callbacks:   additional SB3 callbacks merged alongside EvalCallback

    Returns:
        (best_model, eval_results) where eval_results has 'mean_reward' and
        'std_reward' from the last evaluation checkpoint.
    """
    best_model_path = Path(best_model_path)
    best_model_path.mkdir(parents=True, exist_ok=True)

    model = make_ppo(vec_env, learning_rate=learning_rate, verbose=verbose)

    # EvalCallback.eval_freq is per-env steps; convert total freq to per-env.
    per_env_eval_freq = max(eval_freq // vec_env.num_envs, 1)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(best_model_path),
        log_path=str(best_model_path),
        eval_freq=per_env_eval_freq,
        n_eval_episodes=5,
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
    else:
        log.warning(
            "evaluations.npz not found; mean_reward=0.0 is a fallback, "
            "not an actual evaluation result"
        )

    log.info(
        f"Training complete | best mean_reward={eval_results['mean_reward']:.4f}"
    )
    return best_model, eval_results
