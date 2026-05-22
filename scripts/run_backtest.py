"""Run a backtest using the champion LSTM model on historical data.

Usage:
    python scripts/run_backtest.py
    python scripts/run_backtest.py --split val
    python scripts/run_backtest.py --parquet data/processed/XAUUSDm_features.parquet

Output:
    Console report + JSON saved to data/backtest_<split>_results.json
"""
from __future__ import annotations

import json
from pathlib import Path

import click
import numpy as np
import pandas as pd
import torch

from src.backtest.backtester import Backtester
from src.models.model_registry import ModelRegistry
from src.utils.logging import get_logger, setup_logging

log = get_logger(__name__)

# Feature columns layout (must match build_features.py)
_REGIME_COLS = ["regime_trending", "regime_ranging", "regime_volatile", "regime_confidence"]
_ACCOUNT_COLS = ["account_equity_ratio", "account_floating_pnl"]


def _compute_probs(
    model: torch.nn.Module,
    scaler: object,
    feature_array: np.ndarray,
    seq_len: int = 60,
    batch_size: int = 512,
) -> np.ndarray:
    """Run LSTM inference over all bars. Returns probs array shape (n, 3).

    Bars with fewer than seq_len history get uniform probs [1/3, 1/3, 1/3].
    """
    n = len(feature_array)
    probs = np.full((n, 3), 1.0 / 3.0, dtype=np.float32)

    scaled = scaler.transform(feature_array)

    windows = []
    indices = []
    for i in range(seq_len - 1, n):
        windows.append(scaled[i - seq_len + 1: i + 1])
        indices.append(i)

    if not windows:
        log.warning(f"Not enough bars for inference (need >= seq_len={seq_len})")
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

    log.info(f"LSTM inference complete: {len(windows)} windows over {n} bars")
    return probs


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
    "--registry-dir",
    default="data/models/registry",
    show_default=True,
    type=click.Path(),
    help="Model registry directory",
)
@click.option(
    "--split",
    default="test",
    type=click.Choice(["train", "val", "test"]),
    show_default=True,
    help="Which data split to backtest",
)
@click.option(
    "--output-dir",
    default="data",
    show_default=True,
    type=click.Path(),
    help="Directory to save results JSON",
)
@click.option(
    "--initial-equity",
    default=10_000.0,
    show_default=True,
    type=float,
    help="Starting equity in USD",
)
@click.option(
    "--confidence",
    default=0.25,
    show_default=True,
    type=float,
    help="Minimum directional probability to open a trade",
)
@click.option(
    "--seq-len",
    default=60,
    show_default=True,
    type=int,
    help="LSTM window length (must match training seq_len)",
)
def cli(
    parquet: str,
    split_info: str,
    registry_dir: str,
    split: str,
    output_dir: str,
    initial_equity: float,
    confidence: float,
    seq_len: int,
) -> None:
    """Run backtest with champion LSTM model and print performance report."""
    setup_logging()

    # 1. Load champion model
    log.info("Loading champion model...")
    registry = ModelRegistry(registry_dir)
    model, scaler, metadata = registry.load_champion()
    log.info(
        f"Champion: {metadata['version']} | "
        f"val_f1_macro={metadata['metrics'].get('val_f1_macro', 0):.4f}"
    )

    # 2. Load parquet
    log.info(f"Loading features from {parquet}...")
    df = pd.read_parquet(parquet)

    # 3. Determine split boundaries
    with open(split_info) as f:
        info = json.load(f)
    train_end = int(info["train_end_idx"])
    val_end = int(info["val_end_idx"])
    n_total = len(df)

    if split == "train":
        start_idx, end_idx = 0, train_end
    elif split == "val":
        start_idx, end_idx = train_end, val_end
    else:  # test
        start_idx, end_idx = val_end, n_total

    log.info(f"Split '{split}': rows {start_idx}..{end_idx} ({end_idx - start_idx} bars)")
    df_split = df.iloc[start_idx:end_idx].reset_index(drop=True)

    # 4. Extract feature array (48 cols)
    from src.features.feature_engine import FEATURE_NAMES
    feat_cols = FEATURE_NAMES + _REGIME_COLS + _ACCOUNT_COLS
    feature_array = df_split[feat_cols].to_numpy(dtype=np.float64)

    # 5. Run LSTM inference
    probs = _compute_probs(model, scaler, feature_array, seq_len=seq_len)

    # 6. Extract raw OHLCV + time
    close = df_split["close"].to_numpy(dtype=np.float64)
    high = df_split["high"].to_numpy(dtype=np.float64)
    low = df_split["low"].to_numpy(dtype=np.float64)
    # ATR: use atr_14_norm * close as approximate ATR (feature index 18 is normalized)
    # Prefer 'atr_14' column if available, else fall back to atr_14_norm * close
    if "atr_14" in df_split.columns:
        atr = df_split["atr_14"].to_numpy(dtype=np.float64)
    else:
        atr_norm = df_split["atr_14_norm"].to_numpy(dtype=np.float64)
        atr = atr_norm * close

    # Hours UTC from timestamp
    timestamps = pd.to_datetime(df_split["timestamp"])
    hours_utc = timestamps.dt.hour.to_numpy(dtype=np.int32)

    # 7. Run backtest
    log.info("Running backtest...")
    bt = Backtester(
        initial_equity=initial_equity,
        confidence_threshold=confidence,
    )
    result = bt.run(close, high, low, atr, probs, hours_utc)
    m = result.metrics

    # 8. Print report
    print("\n" + "=" * 60)
    print(f"BACKTEST REPORT  |  Split: {split.upper()}  |  Bars: {result.n_bars}")
    print("=" * 60)
    print(f"  Total trades:      {m['total_trades']}")
    print(f"  Win rate:          {m['win_rate'] * 100:.1f}%")
    print(f"  Profit factor:     {m['profit_factor']:.2f}")
    print(f"  Total return:      {m['total_return_pct']:.2f}%")
    print(f"  Annual return:     {m['annual_return_pct']:.2f}%")
    print(f"  Sharpe ratio:      {m['sharpe_ratio']:.2f}")
    print(f"  Sortino ratio:     {m['sortino_ratio']:.2f}")
    print(f"  Max drawdown:      {m['max_drawdown_pct']:.2f}%")
    print(f"  Calmar ratio:      {m['calmar_ratio']:.2f}")
    print(f"  Avg PnL/trade:     {m['avg_pnl_pct']:.4f}%")
    print(f"  Avg hold bars:     {m['avg_hold_bars']:.1f}")
    print("=" * 60)

    # Exit reasons breakdown
    if result.trades:
        reasons: dict[str, int] = {}
        for t in result.trades:
            reasons[t.exit_reason] = reasons.get(t.exit_reason, 0) + 1
        print("  Exit reasons:")
        for reason, count in sorted(reasons.items()):
            pct = count / len(result.trades) * 100
            print(f"    {reason:12s}: {count:4d} ({pct:.1f}%)")
        print("=" * 60)

    # 9. Save JSON results
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"backtest_{split}_results.json"
    save_data = {
        "split": split,
        "model_version": metadata["version"],
        "n_bars": result.n_bars,
        "metrics": {
            k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
            for k, v in m.items()
        },
        "equity_curve": result.equity_curve.tolist(),
    }
    out_path.write_text(json.dumps(save_data, indent=2))
    log.info(f"Results saved to {out_path}")


if __name__ == "__main__":
    cli()
