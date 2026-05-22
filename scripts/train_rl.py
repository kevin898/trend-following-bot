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
        action, _ = ppo_model.predict(obs, deterministic=True)
        obs, _, terminated, _, info = env.step(int(action))
        equities.append(float(info["equity"]))
    # env._closed_trades is a private attribute -- TradingEnv does not expose a
    # public property. This access is intentional and safe for evaluation use.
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
# Report formatting helper
# ---------------------------------------------------------------------------

def _fmt(v: float, fmt: str) -> str:
    """Format a metric value safely, converting non-finite floats to strings."""
    if fmt == "d":
        return f"{int(v):>14d}"
    if fmt == "pct":
        return f"{v * 100:>13.1f}%"
    if not np.isfinite(v):
        s = "inf" if v > 0 else "-inf"
        return f"{s:>14s}"
    if fmt == "f1":
        return f"{v:>14.1f}"
    if fmt == "f4":
        return f"{v:>14.4f}"
    return f"{v:>14.2f}"  # f2 default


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

    from src.features.feature_engine import FEATURE_NAMES  # deferred: pandas_ta chain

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

    if train_split == eval_split:
        log.warning(
            f"train_split == eval_split == '{train_split}': "
            "PPO trains and evaluates on the same data -- results will be in-sample"
        )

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
    min_bars_per_env = 200
    if n_envs > n_train // min_bars_per_env:
        raise click.BadParameter(
            f"n_envs={n_envs} too large for {n_train} train bars "
            f"(minimum {min_bars_per_env} bars per env required). "
            f"Use --n-envs <= {max(1, n_train // min_bars_per_env)}",
            param_hint="--n-envs",
        )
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
        verbose=1,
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
        print(f"  {label:<22} {_fmt(pv, fmt)} {_fmt(bv, fmt)}")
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
