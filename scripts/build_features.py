"""Build feature dataset from raw OHLCV Parquet files.

Usage:
    python scripts/build_features.py --symbol XAUUSDm --years 4

Output:
    data/processed/XAUUSDm_features.parquet   -- timestamp + 42 + 4 regime + 2 account + label (50 cols)
    data/models/hmm_regime.pkl                -- fitted HMM model
    data/processed/split_info.json            -- train/val/test boundaries
"""
from __future__ import annotations

import json
from pathlib import Path

import click
import pandas as pd

from src.data.data_quality import DataQualityPipeline
from src.features.feature_engine import FEATURE_NAMES, FeatureEngine
from src.features.label_generator import LabelGenerator
from src.models.hmm_regime import HMMRegimeDetector, add_regime_features
from src.utils.logging import get_logger, setup_logging

log = get_logger(__name__)

REGIME_COLS = ["regime_trending", "regime_ranging", "regime_volatile", "regime_confidence"]
ACCOUNT_STATE_COLS = ["account_equity_ratio", "account_floating_pnl"]


def _load_parquet(raw_dir: Path, symbol: str, timeframe: str) -> pd.DataFrame:
    path = raw_dir / f"{symbol}_{timeframe}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Parquet not found: {path}. Run download_history.py first.")
    df = pd.read_parquet(path)
    log.info(f"Loaded {len(df)} bars from {path}")
    return df


@click.command()
@click.option("--symbol", default="XAUUSDm", show_default=True)
@click.option("--raw-dir", default="data/raw", show_default=True, type=click.Path())
@click.option("--out-dir", default="data/processed", show_default=True, type=click.Path())
@click.option("--models-dir", default="data/models", show_default=True, type=click.Path())
@click.option("--train-split", default=0.70, show_default=True, type=float)
@click.option("--val-split", default=0.15, show_default=True, type=float)
@click.option(
    "--lookahead-bars", default=6, show_default=True, type=int,
    help="Bars ahead for label generation",
)
@click.option(
    "--tp-atr", default=1.5, show_default=True, type=float,
    help="Take-profit as multiple of ATR",
)
@click.option(
    "--sl-atr", default=1.0, show_default=True, type=float,
    help="Stop-loss as multiple of ATR",
)
def cli(
    symbol: str,
    raw_dir: str,
    out_dir: str,
    models_dir: str,
    train_split: float,
    val_split: float,
    lookahead_bars: int,
    tp_atr: float,
    sl_atr: float,
) -> None:
    """Build feature Parquet from raw OHLCV data."""
    setup_logging()
    raw_path = Path(raw_dir)
    out_path = Path(out_dir)
    models_path = Path(models_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    models_path.mkdir(parents=True, exist_ok=True)

    # 1. Load raw Parquet
    log.info("Loading raw OHLCV data...")
    m15_raw = _load_parquet(raw_path, symbol, "M15")
    h1_raw = _load_parquet(raw_path, symbol, "H1")
    h4_raw = _load_parquet(raw_path, symbol, "H4")

    # 2. Data quality clean
    log.info("Running DataQualityPipeline...")
    pipeline = DataQualityPipeline()
    m15, m15_report = pipeline.clean(m15_raw)
    h1, h1_report = pipeline.clean(h1_raw)
    h4, h4_report = pipeline.clean(h4_raw)
    log.info(
        f"Clean results: M15 {m15_report.rows_before}->{m15_report.rows_after}, "
        f"H1 {h1_report.rows_before}->{h1_report.rows_after}, "
        f"H4 {h4_report.rows_before}->{h4_report.rows_after}"
    )

    # 3. Feature engineering
    log.info("Computing 42 technical features...")
    engine = FeatureEngine()
    features = engine.compute(m15, h1, h4)

    # 4. Determine train split for HMM fitting
    n = len(features)
    train_end_idx = int(n * train_split)
    val_end_idx = int(n * (train_split + val_split))

    log.info(
        f"Split: train 0..{train_end_idx}, "
        f"val {train_end_idx}..{val_end_idx}, "
        f"test {val_end_idx}..{n}"
    )

    # 5. Fit HMM on TRAIN H1 data only (no leakage)
    log.info("Fitting HMMRegimeDetector on training H1 data...")
    train_end_ts = features["timestamp"].iloc[train_end_idx]
    h1_train = h1[h1["timestamp"] <= train_end_ts].copy()
    detector = HMMRegimeDetector()
    detector.fit(h1_train)
    hmm_path = models_path / "hmm_regime.pkl"
    detector.save(hmm_path)

    # 6. Add regime features (predict on ALL data using train-fitted model)
    log.info("Adding regime features to all bars...")
    features = add_regime_features(features, h1, detector)

    # 7. Add account state (zeros for historical training data)
    features["account_equity_ratio"] = 1.0
    features["account_floating_pnl"] = 0.0

    # 8. Generate labels
    log.info(f"Generating labels (lookahead={lookahead_bars} bars, TP={tp_atr}xATR)...")
    gen = LabelGenerator()
    labels = gen.generate(m15, lookahead_bars=lookahead_bars, tp_atr_multiple=tp_atr,
                          sl_atr_multiple=sl_atr)
    features["label"] = labels.values

    # 9. Drop warmup NaN rows
    # H4 EMA200 needs ~200 H4 bars = ~3200 M15 bars; detect actual first clean row
    first_clean = features.iloc[:, 1:].notna().all(axis=1).idxmax()
    warmup = int(first_clean)
    features = features.iloc[warmup:].reset_index(drop=True)
    log.info(f"Dropped {warmup} warmup rows; {len(features)} rows remaining")

    # 10. Save output
    out_file = out_path / f"{symbol}_features.parquet"
    features.to_parquet(out_file, engine="pyarrow", index=False)
    log.info(f"Saved {len(features)} rows to {out_file}")

    # Save split info (indices after warmup drop)
    n_after = len(features)
    train_end_after = max(0, train_end_idx - warmup)
    val_end_after = max(0, val_end_idx - warmup)
    split_info = {
        "symbol": symbol,
        "total_rows": n_after,
        "train_end_idx": train_end_after,
        "val_end_idx": val_end_after,
        "train_pct": round(train_end_after / n_after * 100, 1),
        "val_pct": round((val_end_after - train_end_after) / n_after * 100, 1),
        "test_pct": round((n_after - val_end_after) / n_after * 100, 1),
        "feature_cols": FEATURE_NAMES + REGIME_COLS + ACCOUNT_STATE_COLS,
        "label_col": "label",
        "label_map": {"0": "FLAT", "1": "UP", "2": "DOWN"},
    }
    split_path = out_path / "split_info.json"
    split_path.write_text(json.dumps(split_info, indent=2))
    log.info(f"Split info saved to {split_path}")
    log.info("build_features complete.")


if __name__ == "__main__":
    cli()
