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

        n = len(c)
        _adx_df = ta.adx(h, lw, c, length=14)
        if _adx_df is not None:
            adx = _adx_df.filter(like="ADX").iloc[:, 0]
            dmp = _adx_df.filter(like="DMP").iloc[:, 0]
            dmn = _adx_df.filter(like="DMN").iloc[:, 0]
        else:
            _nan = pd.Series(np.full(n, np.nan), index=df.index)
            adx = dmp = dmn = _nan

        _ema8 = ema8 if ema8 is not None else pd.Series(np.full(n, np.nan), index=df.index)
        _ema21 = ema21 if ema21 is not None else pd.Series(np.full(n, np.nan), index=df.index)
        _ema50 = ema50 if ema50 is not None else pd.Series(np.full(n, np.nan), index=df.index)
        _ema200 = ema200 if ema200 is not None else pd.Series(np.full(n, np.nan), index=df.index)

        return pd.DataFrame({
            "ema8_dist": (c - _ema8) / c,
            "ema21_dist": (c - _ema21) / c,
            "ema50_dist": (c - _ema50) / c,
            "ema200_dist": (c - _ema200) / c,
            "ema8_21_cross": np.sign(_ema8 - _ema21),
            "ema21_50_cross": np.sign(_ema21 - _ema50),
            "adx_14": adx / 100.0,
            "dmp_14": dmp / 100.0,
            "dmn_14": dmn / 100.0,
            "ema50_slope": (_ema50 - _ema50.shift(5)) / _ema50.shift(5),
        }, index=df.index)

    # -- Volatility (6) -------------------------------------------------------

    def _volatility(self, df: pd.DataFrame) -> pd.DataFrame:
        """6 volatility features."""
        c = df["close"]
        h = df["high"]
        lw = df["low"]
        hl = h - lw
        n = len(c)
        _nan = pd.Series(np.full(n, np.nan), index=df.index)

        _atr = ta.atr(h, lw, c, length=14)
        atr = _atr if _atr is not None else _nan
        atr_norm = atr / c
        atr_ratio = atr / atr.rolling(20, min_periods=1).mean()

        _bb = ta.bbands(c, length=20, std=2)
        # pandas_ta bbands columns: BBL, BBM, BBU, BBB (bandwidth), BBP (percent B)
        if _bb is not None:
            bb_pct = _bb.filter(like="BBP").iloc[:, 0]
            bb_width = _bb.filter(like="BBB").iloc[:, 0]
        else:
            bb_pct = bb_width = _nan

        _kama = ta.kama(c, length=10)
        kama = _kama if _kama is not None else _nan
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
        n = len(c)
        _nan = pd.Series(np.full(n, np.nan), index=df.index)

        _rsi = ta.rsi(c, length=14)
        rsi = (_rsi / 100.0) if _rsi is not None else _nan

        _macd_df = ta.macd(c)
        # pandas_ta macd columns: MACD_12_26_9, MACDh_12_26_9, MACDs_12_26_9
        if _macd_df is not None:
            macd_line = _macd_df.filter(like="MACD_").iloc[:, 0]
            macd_hist_raw = _macd_df.filter(like="MACDh").iloc[:, 0]
            macd_signal = _macd_df.filter(like="MACDs").iloc[:, 0]
        else:
            macd_line = macd_hist_raw = macd_signal = _nan
        _atr = ta.atr(h, lw, c, length=14)
        atr = _atr if _atr is not None else _nan
        macd_hist_norm = macd_hist_raw / (atr + 1e-8)
        macd_cross = np.sign(macd_line - macd_signal)

        _cci = ta.cci(h, lw, c, length=20)
        cci = (_cci / 100.0) if _cci is not None else _nan

        _stoch_df = ta.stoch(h, lw, c)
        # pandas_ta stoch columns: STOCHk_14_3_3, STOCHd_14_3_3
        if _stoch_df is not None:
            stoch_k = _stoch_df.filter(like="STOCHk").iloc[:, 0] / 100.0
            stoch_d = _stoch_df.filter(like="STOCHd").iloc[:, 0] / 100.0
        else:
            stoch_k = stoch_d = _nan

        # Williams %R: returns [-100, 0]; convert to [0, 1]
        _willr_raw = ta.willr(h, lw, c, length=14)
        willr = ((_willr_raw + 100.0) / 100.0) if _willr_raw is not None else _nan

        _roc = ta.roc(c, length=10)
        roc = (_roc / 100.0) if _roc is not None else _nan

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

    # -- Multi-timeframe (6) --------------------------------------------------

    def _multi_timeframe(
        self, m15: pd.DataFrame, h1: pd.DataFrame, h4: pd.DataFrame
    ) -> pd.DataFrame:
        """6 multi-timeframe features merged from H1 and H4.

        Anti-lookahead: shift H1/H4 features by 1 bar before merging.
        H1 bar at timestamp T is COMPLETE at T+1h -- only visible to M15 bars after T+1h.
        """
        h1_feats = self._compute_h1_base(h1)
        h4_feats = self._compute_h4_base(h4)

        # Shift values by 1 row: bar at T now shows previous bar's features
        for col in ["h1_ema50_slope", "h1_adx", "h1_rsi"]:
            h1_feats[col] = h1_feats[col].shift(1)
        for col in ["h4_ema200_dist", "h4_trend"]:
            h4_feats[col] = h4_feats[col].shift(1)

        m15_ts = m15[["timestamp"]].copy()

        merged = pd.merge_asof(
            m15_ts.sort_values("timestamp"),
            h1_feats.sort_values("timestamp"),
            on="timestamp",
            direction="backward",
        )
        merged = pd.merge_asof(
            merged.sort_values("timestamp"),
            h4_feats.sort_values("timestamp"),
            on="timestamp",
            direction="backward",
        )
        merged = merged.reset_index(drop=True)

        htf_alignment = (
            np.sign(merged["h1_ema50_slope"]) == merged["h4_trend"]
        ).astype(float)

        return pd.DataFrame({
            "h1_ema50_slope": merged["h1_ema50_slope"].values,
            "h1_adx": merged["h1_adx"].values,
            "h4_ema200_dist": merged["h4_ema200_dist"].values,
            "h1_rsi": merged["h1_rsi"].values,
            "h4_trend": merged["h4_trend"].values,
            "htf_alignment": htf_alignment.values,
        }, index=m15.index)

    def _compute_h1_base(self, h1: pd.DataFrame) -> pd.DataFrame:
        """H1-level features used for multi-TF merge (timestamp preserved as column)."""
        c = h1["close"]
        h = h1["high"]
        lw = h1["low"]
        n = len(c)
        _ema50 = ta.ema(c, length=50)
        ema50 = _ema50 if _ema50 is not None else pd.Series(np.full(n, np.nan), index=c.index)
        _adx_df = ta.adx(h, lw, c, length=14)
        if _adx_df is not None:
            adx = _adx_df.filter(like="ADX").iloc[:, 0]
        else:
            adx = pd.Series(np.full(n, np.nan), index=c.index)
        _rsi = ta.rsi(c, length=14)
        rsi = (_rsi / 100.0) if _rsi is not None else pd.Series(np.full(n, np.nan), index=c.index)
        return pd.DataFrame({
            "timestamp": h1["timestamp"],
            "h1_ema50_slope": ((ema50 - ema50.shift(5)) / ema50.shift(5)).values,
            "h1_adx": (adx / 100.0).values,
            "h1_rsi": rsi.values,
        })

    def _compute_h4_base(self, h4: pd.DataFrame) -> pd.DataFrame:
        """H4-level features used for multi-TF merge (timestamp preserved as column)."""
        c = h4["close"]
        n = len(c)
        _ema50 = ta.ema(c, length=50)
        _ema200 = ta.ema(c, length=200)
        ema50 = _ema50 if _ema50 is not None else pd.Series(np.full(n, np.nan), index=c.index)
        ema200 = _ema200 if _ema200 is not None else pd.Series(np.full(n, np.nan), index=c.index)
        return pd.DataFrame({
            "timestamp": h4["timestamp"],
            "h4_ema200_dist": ((c - ema200) / c).values,
            "h4_trend": np.sign(ema50 - ema200).values,
        })

    # -- Session/Time (4) -----------------------------------------------------

    def _session_time(self, df: pd.DataFrame) -> pd.DataFrame:
        """4 session/time features."""
        hour = df["timestamp"].dt.hour  # UTC

        # London: 07:00-17:00 UTC; New York: 13:00-22:00 UTC
        is_london = ((hour >= 7) & (hour < 17)).astype(float)
        is_ny = ((hour >= 13) & (hour < 22)).astype(float)

        two_pi = 2.0 * np.pi
        hour_f = hour.astype(float)
        hour_sin = np.sin(two_pi * hour_f / 24.0)
        hour_cos = np.cos(two_pi * hour_f / 24.0)

        return pd.DataFrame({
            "is_london": is_london.values,
            "is_ny": is_ny.values,
            "hour_sin": hour_sin.values,
            "hour_cos": hour_cos.values,
        }, index=df.index)
