"""Forward-looking label generator for LSTM training.

Labels are targets, NOT features. The label at bar T uses bars T+1..T+lookahead_bars.
This is intentional lookahead for supervision -- features at T must never use future data.

Label values:
  0 = FLAT  -- neither TP nor directional target hit in lookahead window
  1 = UP    -- price hit close + tp_atr_multiple * ATR before hitting stop loss
  2 = DOWN  -- price hit close - tp_atr_multiple * ATR before hitting stop loss
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pandas_ta as ta

from src.utils.logging import get_logger

log = get_logger(__name__)


class LabelGenerator:
    """Generate UP/FLAT/DOWN labels by simulating TP/SL trigger in future bars.

    Usage:
        gen = LabelGenerator()
        labels = gen.generate(m15_df, lookahead_bars=6, tp_atr_multiple=1.5)
        # Returns pd.Series with same index as m15_df; NaN for last lookahead_bars rows
    """

    UP: int = 1
    FLAT: int = 0
    DOWN: int = 2

    def generate(
        self,
        df: pd.DataFrame,
        lookahead_bars: int = 6,
        tp_atr_multiple: float = 1.5,
        sl_atr_multiple: float = 1.0,
        atr_length: int = 14,
    ) -> pd.Series:
        """Generate labels. Last lookahead_bars rows will be NaN."""
        # Compute Wilder ATR; fill NaN warm-up values with rolling TR mean (min_periods=1)
        tr = df["high"].sub(df["low"])
        atr_fallback = tr.rolling(atr_length, min_periods=1).mean()
        atr_wilder = ta.atr(df["high"], df["low"], df["close"], length=atr_length)
        atr = atr_fallback if atr_wilder is None else atr_wilder.fillna(atr_fallback)

        close = df["close"].values
        high = df["high"].values
        low = df["low"].values
        atr_vals = atr.values
        n = len(df)

        labels = np.full(n, np.nan)

        for i in range(n - lookahead_bars):
            if np.isnan(atr_vals[i]) or atr_vals[i] == 0:
                labels[i] = self.FLAT
                continue

            c0 = close[i]
            a0 = atr_vals[i]
            tp_up = c0 + tp_atr_multiple * a0
            sl_up = c0 - sl_atr_multiple * a0
            tp_dn = c0 - tp_atr_multiple * a0
            sl_dn = c0 + sl_atr_multiple * a0

            label = self.FLAT

            # Check UP: TP hit before SL in future bars
            for j in range(1, lookahead_bars + 1):
                fh = high[i + j]
                fl = low[i + j]
                if fl <= sl_up:
                    break  # SL hit -> not UP
                if fh >= tp_up:
                    label = self.UP
                    break

            if label == self.FLAT:
                # Check DOWN: TP hit before SL in future bars
                for j in range(1, lookahead_bars + 1):
                    fh = high[i + j]
                    fl = low[i + j]
                    if fh >= sl_dn:
                        break  # SL hit -> not DOWN
                    if fl <= tp_dn:
                        label = self.DOWN
                        break

            labels[i] = label

        result = pd.Series(labels, index=df.index, dtype=float)
        up_count = int((result == self.UP).sum())
        dn_count = int((result == self.DOWN).sum())
        flat_count = int((result == self.FLAT).sum())
        log.info(
            f"Labels: UP={up_count} ({up_count / max(n, 1) * 100:.1f}%), "
            f"DOWN={dn_count} ({dn_count / max(n, 1) * 100:.1f}%), "
            f"FLAT={flat_count} ({flat_count / max(n, 1) * 100:.1f}%)"
        )
        return result
