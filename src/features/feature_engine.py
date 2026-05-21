"""Feature engineering -- 42 technical features from M15/H1/H4 OHLCV.

Feature groups:
  Price action (8): returns, log return, body/wick ratio, gap, candle range
  Trend (10):       EMA distances, EMA cross signals, ADX, +DI, -DI, EMA slope
  Volatility (6):   ATR, ATR ratio, Bollinger %B/width, KAMA distance, Chaikin vol
  Momentum (8):     RSI, MACD hist, MACD cross, CCI, Stoch K/D, Williams %R, ROC
  Multi-TF (6):     H1 EMA slope, H1 ADX, H4 EMA200 dist, H1 RSI, H4 trend, alignment
  Session/Time (4): is_london, is_ny, hour_sin, hour_cos

Total: 42 features.  Add HMM regime (4) + account state (2) = 48 for LSTM input.
All features at row i use only data from rows 0..i (no lookahead).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pandas_ta as ta

from src.utils.logging import get_logger

log = get_logger(__name__)

FEATURE_NAMES: list[str] = [
    # Price action (8)
    "return_1", "return_3", "return_5", "return_10",
    "log_return", "body_ratio", "gap", "candle_range",
    # Trend (10)
    "ema8_dist", "ema21_dist", "ema50_dist", "ema200_dist",
    "ema8_21_cross", "ema21_50_cross",
    "adx_14", "dmp_14", "dmn_14", "ema50_slope",
    # Volatility (6)
    "atr_14_norm", "atr_ratio", "bb_pct", "bb_width",
    "kama_dist", "chaikin_vol",
    # Momentum (8)
    "rsi_14", "macd_hist", "macd_cross",
    "cci_20", "stoch_k", "stoch_d", "willr_14", "roc_10",
    # Multi-timeframe (6)
    "h1_ema50_slope", "h1_adx", "h4_ema200_dist",
    "h1_rsi", "h4_trend", "htf_alignment",
    # Session/Time (4)
    "is_london", "is_ny", "hour_sin", "hour_cos",
]


class FeatureEngine:
    """Compute 42 technical features from M15/H1/H4 OHLCV DataFrames.

    Usage:
        engine = FeatureEngine()
        features_df = engine.compute(m15_df, h1_df, h4_df)
        # Returns DataFrame with 'timestamp' + FEATURE_NAMES columns
    """

    def compute(
        self,
        m15_df: pd.DataFrame,
        h1_df: pd.DataFrame,
        h4_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Compute all 42 features. Returns DataFrame aligned to M15 bars."""
        m15 = m15_df.sort_values("timestamp").reset_index(drop=True)
        h1 = h1_df.sort_values("timestamp").reset_index(drop=True)
        h4 = h4_df.sort_values("timestamp").reset_index(drop=True)

        parts = [
            pd.DataFrame({"timestamp": m15["timestamp"]}),
            self._price_action(m15),
            self._trend(m15),
            self._volatility(m15),
            self._momentum(m15),
            self._multi_timeframe(m15, h1, h4),
            self._session_time(m15),
        ]
        result = pd.concat(parts, axis=1)

        missing = [n for n in FEATURE_NAMES if n not in result.columns]
        if missing:
            raise RuntimeError(f"Missing features after compute: {missing}")

        log.info(
            f"Computed {len(FEATURE_NAMES)} features for {len(result)} M15 bars "
            f"({result['timestamp'].min()} to {result['timestamp'].max()})"
        )
        return result

    # -- Price action (8) -----------------------------------------------------

    def _price_action(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df["close"]
        o = df["open"]
        h = df["high"]
        lw = df["low"]
        hl = h - lw

        return pd.DataFrame({
            "return_1": c.pct_change(1),
            "return_3": c.pct_change(3),
            "return_5": c.pct_change(5),
            "return_10": c.pct_change(10),
            "log_return": np.log(c / c.shift(1)),
            "body_ratio": (c - o).abs() / (hl + 1e-8),
            "gap": (o - c.shift(1)) / c.shift(1),
            "candle_range": hl / c,
        }, index=df.index)

    # -- Trend (10) -----------------------------------------------------------

    def _trend(self, df: pd.DataFrame) -> pd.DataFrame:
        c = df["close"]
        h = df["high"]
        lw = df["low"]

        ema8 = ta.ema(c, length=8)
        ema21 = ta.ema(c, length=21)
        ema50 = ta.ema(c, length=50)
        ema200 = ta.ema(c, length=200)

        adx_df = ta.adx(h, lw, c, length=14)
        adx = adx_df.filter(like="ADX").iloc[:, 0]
        dmp = adx_df.filter(like="DMP").iloc[:, 0]
        dmn = adx_df.filter(like="DMN").iloc[:, 0]

        return pd.DataFrame({
            "ema8_dist": (c - ema8) / c,
            "ema21_dist": (c - ema21) / c,
            "ema50_dist": (c - ema50) / c,
            "ema200_dist": (c - ema200) / c,
            "ema8_21_cross": np.sign(ema8 - ema21),
            "ema21_50_cross": np.sign(ema21 - ema50),
            "adx_14": adx / 100.0,
            "dmp_14": dmp / 100.0,
            "dmn_14": dmn / 100.0,
            "ema50_slope": (ema50 - ema50.shift(5)) / ema50.shift(5),
        }, index=df.index)

    # -- Volatility (6) -------------------------------------------------------

    def _volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        """6 volatility features."""
        c = df["close"]
        h = df["high"]
        lw = df["low"]
        hl = h - lw

        atr = ta.atr(h, lw, c, length=14)
        atr_norm = atr / c
        atr_ratio = atr / atr.rolling(20, min_periods=1).mean()

        bb = ta.bbands(c, length=20, std=2)
        # pandas_ta bbands columns: BBL, BBM, BBU, BBB (bandwidth), BBP (percent B)
        bb_pct = bb.filter(like="BBP").iloc[:, 0]
        bb_width = bb.filter(like="BBB").iloc[:, 0]

        kama = ta.kama(c, length=10)
        kama_dist = (c - kama) / c

        # Chaikin Volatility: 10-period EMA of (High-Low), then 10-period ROC
        hl_ema = hl.ewm(span=10, adjust=False).mean()
        chaikin_vol = hl_ema.pct_change(10)

        return pd.DataFrame({
            "atr_14_norm": atr_norm,
            "atr_ratio": atr_ratio,
            "bb_pct": bb_pct,
            "bb_width": bb_width,
            "kama_dist": kama_dist,
            "chaikin_vol": chaikin_vol,
        }, index=df.index)

    # -- Momentum (8) ---------------------------------------------------------

    def _momentum(self, df: pd.DataFrame) -> pd.DataFrame:
        """8 momentum features."""
        c = df["close"]
        h = df["high"]
        lw = df["low"]

        rsi = ta.rsi(c, length=14) / 100.0

        macd_df = ta.macd(c)
        # pandas_ta macd columns: MACD_12_26_9, MACDh_12_26_9, MACDs_12_26_9
        macd_line = macd_df.filter(like="MACD_").iloc[:, 0]
        macd_hist_raw = macd_df.filter(like="MACDh").iloc[:, 0]
        macd_signal = macd_df.filter(like="MACDs").iloc[:, 0]
        atr = ta.atr(h, lw, c, length=14)
        macd_hist_norm = macd_hist_raw / (atr + 1e-8)
        macd_cross = np.sign(macd_line - macd_signal)

        cci = ta.cci(h, lw, c, length=20) / 100.0

        stoch_df = ta.stoch(h, lw, c)
        # pandas_ta stoch columns: STOCHk_14_3_3, STOCHd_14_3_3
        stoch_k = stoch_df.filter(like="STOCHk").iloc[:, 0] / 100.0
        stoch_d = stoch_df.filter(like="STOCHd").iloc[:, 0] / 100.0

        # Williams %R: returns [-100, 0]; convert to [0, 1]
        willr_raw = ta.willr(h, lw, c, length=14)
        willr = (willr_raw + 100.0) / 100.0

        roc = ta.roc(c, length=10) / 100.0

        return pd.DataFrame({
            "rsi_14": rsi,
            "macd_hist": macd_hist_norm,
            "macd_cross": macd_cross,
            "cci_20": cci,
            "stoch_k": stoch_k,
            "stoch_d": stoch_d,
            "willr_14": willr,
            "roc_10": roc,
        }, index=df.index)

    # -- Multi-timeframe (6) -- placeholder, implemented in Task 4 ------------

    def _multi_timeframe(
        self, m15: pd.DataFrame, h1: pd.DataFrame, h4: pd.DataFrame
    ) -> pd.DataFrame:
        n = len(m15)
        return pd.DataFrame({
            "h1_ema50_slope": np.full(n, np.nan),
            "h1_adx": np.full(n, np.nan),
            "h4_ema200_dist": np.full(n, np.nan),
            "h1_rsi": np.full(n, np.nan),
            "h4_trend": np.full(n, np.nan),
            "htf_alignment": np.full(n, np.nan),
        }, index=m15.index)

    # -- Session/Time (4) -- placeholder, implemented in Task 4 ---------------

    def _session_time(self, df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        return pd.DataFrame({
            "is_london": np.full(n, np.nan),
            "is_ny": np.full(n, np.nan),
            "hour_sin": np.full(n, np.nan),
            "hour_cos": np.full(n, np.nan),
        }, index=df.index)
