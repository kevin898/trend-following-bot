"""Data quality pipeline - clean raw OHLCV DataFrames before feature engineering."""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class QualityReport:
    duplicates_removed: int = 0
    ohlc_violations: int = 0
    spikes_flagged: int = 0
    rows_before: int = 0
    rows_after: int = 0


class DataQualityPipeline:
    """Clean OHLCV DataFrames: remove duplicates, OHLC violations, and spike candles.

    Usage:
        pipeline = DataQualityPipeline()
        clean_df, report = pipeline.clean(raw_df)
    """

    SPIKE_ATR_MULTIPLE: float = 10.0  # candle range > 10x rolling avg -> spike

    def clean(self, df: pd.DataFrame) -> tuple[pd.DataFrame, QualityReport]:
        """Return (cleaned_df, report). Input must have OHLCV + timestamp columns."""
        report = QualityReport(rows_before=len(df))
        if df.empty:
            report.rows_after = 0
            return df.copy(), report
        df = df.copy().sort_values("timestamp").reset_index(drop=True)

        # 1. Remove duplicate timestamps
        before = len(df)
        df = df.drop_duplicates(subset=["timestamp"]).reset_index(drop=True)
        report.duplicates_removed = before - len(df)

        # 2. Remove OHLC consistency violations (high < low, open/close outside high-low)
        mask = (
            (df["high"] < df["low"])
            | (df["open"] > df["high"])
            | (df["open"] < df["low"])
            | (df["close"] > df["high"])
            | (df["close"] < df["low"])
        )
        report.ohlc_violations = int(mask.sum())
        df = df[~mask].reset_index(drop=True)

        # 3. Remove spike candles: range > SPIKE_ATR_MULTIPLE x rolling average range
        hl = df["high"] - df["low"]
        rolling_avg = hl.rolling(14, min_periods=1).mean()
        spike_mask = hl > self.SPIKE_ATR_MULTIPLE * rolling_avg
        report.spikes_flagged = int(spike_mask.sum())
        df = df[~spike_mask].reset_index(drop=True)

        report.rows_after = len(df)
        if report.duplicates_removed or report.ohlc_violations or report.spikes_flagged:
            log.warning(
                f"Quality issues: {report.duplicates_removed} dups, "
                f"{report.ohlc_violations} OHLC violations, "
                f"{report.spikes_flagged} spikes -- "
                f"{report.rows_before} -> {report.rows_after} rows"
            )
        return df, report
