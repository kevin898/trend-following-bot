"""Historical OHLCV collector. Pulls bars from MT5, returns tidy DataFrame, saves Parquet."""
from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pathlib import Path
from types import ModuleType
from typing import Any

import pandas as pd

from src.utils.logging import get_logger

log = get_logger(__name__)


class Timeframe(StrEnum):
    M5 = "M5"
    M15 = "M15"
    H1 = "H1"
    H4 = "H4"
    D1 = "D1"


_OUTPUT_COLUMNS: list[str] = [
    "timestamp", "open", "high", "low", "close", "volume", "spread",
]


class MT5Collector:
    """Fetch historical OHLCV bars from MT5 and persist to Parquet.

    Caller is responsible for connecting MT5 first (via MT5Connector).
    """

    def __init__(self, mt5_module: ModuleType | Any | None = None) -> None:
        if mt5_module is None:
            import MetaTrader5 as _mt5
            self._mt5 = _mt5
        else:
            self._mt5 = mt5_module

    def _timeframe_const(self, tf: Timeframe) -> int:
        mapping = {
            Timeframe.M5: self._mt5.TIMEFRAME_M5 if hasattr(self._mt5, "TIMEFRAME_M5") else 5,
            Timeframe.M15: self._mt5.TIMEFRAME_M15,
            Timeframe.H1: self._mt5.TIMEFRAME_H1,
            Timeframe.H4: self._mt5.TIMEFRAME_H4,
            Timeframe.D1: self._mt5.TIMEFRAME_D1 if hasattr(self._mt5, "TIMEFRAME_D1") else 1440,
        }
        return mapping[tf]

    _CHUNK_DAYS: int = 365  # MT5 API has a per-call bar limit; chunk by year to stay safe

    def fetch_bars(
        self,
        symbol: str,
        timeframe: Timeframe,
        date_from: datetime,
        date_to: datetime,
    ) -> pd.DataFrame:
        """Fetch bars in [date_from, date_to). Returns DataFrame with columns _OUTPUT_COLUMNS.

        Automatically chunks large date ranges to stay within MT5 per-call limits.
        """
        self._mt5.symbol_select(symbol, True)

        total_days = (date_to - date_from).days
        if total_days > self._CHUNK_DAYS:
            return self._fetch_chunked(symbol, timeframe, date_from, date_to)

        return self._fetch_range(symbol, timeframe, date_from, date_to)

    def _fetch_chunked(
        self,
        symbol: str,
        timeframe: Timeframe,
        date_from: datetime,
        date_to: datetime,
    ) -> pd.DataFrame:
        """Split date range into yearly chunks and concatenate."""
        from datetime import timedelta

        chunks: list[pd.DataFrame] = []
        chunk_start = date_from
        while chunk_start < date_to:
            chunk_end = min(chunk_start + timedelta(days=self._CHUNK_DAYS), date_to)
            chunk_df = self._fetch_range(symbol, timeframe, chunk_start, chunk_end)
            if not chunk_df.empty:
                chunks.append(chunk_df)
            chunk_start = chunk_end

        if not chunks:
            log.warning(f"no bars returned for {symbol} {timeframe} {date_from}..{date_to}")
            return pd.DataFrame(columns=_OUTPUT_COLUMNS)

        df = (
            pd.concat(chunks, ignore_index=True)
            .drop_duplicates("timestamp")
            .sort_values("timestamp")
        )
        log.info(f"fetched {len(df)} bars total (chunked)")
        return df

    def _fetch_range(
        self,
        symbol: str,
        timeframe: Timeframe,
        date_from: datetime,
        date_to: datetime,
    ) -> pd.DataFrame:
        """Single copy_rates_range call — no chunking."""
        tf_const = self._timeframe_const(timeframe)
        log.info(f"fetch_bars symbol={symbol} tf={timeframe} from={date_from} to={date_to}")

        rates = self._mt5.copy_rates_range(symbol, tf_const, date_from, date_to)
        if rates is None:
            code, msg = self._mt5.last_error()
            raise RuntimeError(f"copy_rates_range failed ({code}): {msg}")

        if len(rates) == 0:
            log.warning(f"no bars returned for {symbol} {timeframe} {date_from}..{date_to}")
            return pd.DataFrame(columns=_OUTPUT_COLUMNS)

        df = pd.DataFrame(rates)
        df["timestamp"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df = df.rename(columns={"tick_volume": "volume"})
        df = df[["timestamp", "open", "high", "low", "close", "volume", "spread"]]
        log.info(f"fetched {len(df)} bars")
        return df

    def save_to_parquet(
        self,
        df: pd.DataFrame,
        out_dir: Path | str,
        symbol: str,
        timeframe: Timeframe,
    ) -> Path:
        """Save DataFrame to `<out_dir>/<symbol>_<timeframe>.parquet`."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{symbol}_{timeframe.value}.parquet"
        df.to_parquet(out_path, engine="pyarrow", index=False)
        log.info(f"saved {len(df)} rows to {out_path}")
        return out_path
