"""CLI: download N years of historical OHLCV for a symbol across all timeframes.

Usage:
    python scripts/download_history.py --symbol XAUUSD --years 5
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import click

from src.config import load_settings
from src.data.mt5_collector import MT5Collector, Timeframe
from src.data.mt5_connector import MT5Connector
from src.utils.logging import get_logger, setup_logging

log = get_logger(__name__)


def _import_mt5() -> ModuleType | Any:
    """Lazy MT5 import; patched in tests."""
    import MetaTrader5 as mt5
    return mt5


@click.command()
@click.option("--symbol", required=True, help="Trading symbol, e.g. XAUUSD")
@click.option("--years", default=5, type=int, help="Years of history to fetch")
@click.option("--settings", default="config/settings.yaml", type=click.Path(exists=True))
@click.option("--output", default=None, type=click.Path(), help="Override output dir")
def cli(symbol: str, years: int, settings: str, output: str | None) -> None:
    """Download historical bars and save Parquet for M15/H1/H4."""
    cfg = load_settings(yaml_path=Path(settings))
    setup_logging(log_dir=cfg.paths.logs, level=cfg.logging.level)

    out_dir = Path(output) if output else Path(cfg.paths.data_raw)
    out_dir.mkdir(parents=True, exist_ok=True)

    date_to = datetime.now(tz=UTC)
    date_from = date_to - timedelta(days=365 * years)
    log.info(f"download window: {date_from.isoformat()} → {date_to.isoformat()}")

    mt5_module = _import_mt5()

    connector = MT5Connector(
        login=cfg.mt5.login,
        password=cfg.mt5.password,
        server=cfg.mt5.server,
        timeout_ms=cfg.mt5.connection_timeout_ms,
        mt5_module=mt5_module,
    )

    with connector:
        collector = MT5Collector(mt5_module=mt5_module)
        for tf_str in cfg.trading.timeframes:
            tf = Timeframe(tf_str)
            df = collector.fetch_bars(symbol, tf, date_from, date_to)
            if df.empty:
                log.warning(f"no data for {symbol} {tf}")
                continue
            collector.save_to_parquet(df, out_dir, symbol, tf)

    log.info("download complete")


if __name__ == "__main__":
    cli()
