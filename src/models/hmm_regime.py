"""3-state Gaussian HMM for market regime detection on H1 data.

States (semantic, assigned post-hoc by ADX level):
  0 = Trending  -- high ADX, directional moves
  1 = Ranging   -- medium ADX
  2 = Volatile  -- low ADX, choppy

Usage:
    detector = HMMRegimeDetector()
    detector.fit(h1_train_df)
    detector.save("data/models/hmm_regime.pkl")

    # Later, for inference:
    detector = HMMRegimeDetector.load("data/models/hmm_regime.pkl")
    m15_with_regime = add_regime_features(m15_features_df, h1_df, detector)
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_ta as ta
from hmmlearn import hmm

from src.utils.logging import get_logger

log = get_logger(__name__)

_REGIME_COLS = ["regime_trending", "regime_ranging", "regime_volatile", "regime_confidence"]
STATE_NAMES = {0: "Trending", 1: "Ranging", 2: "Volatile"}


class HMMRegimeDetector:
    """3-state Gaussian HMM trained on H1 (returns, ATR ratio, ADX).

    After fit(), states are remapped so that:
      State 0 = highest mean ADX (Trending)
      State 1 = medium mean ADX (Ranging)
      State 2 = lowest mean ADX (Volatile / choppy)
    """

    N_COMPONENTS: int = 3
    N_ITER: int = 100

    def __init__(self) -> None:
        self._model: hmm.GaussianHMM | None = None
        self._state_map: dict[int, int] = {}  # raw HMM state -> semantic state

    def _extract_features(self, h1_df: pd.DataFrame) -> np.ndarray:
        """Extract 3-feature input: returns, ATR ratio, ADX."""
        c = h1_df["close"]
        h = h1_df["high"]
        lw = h1_df["low"]

        returns = c.pct_change().fillna(0.0).values
        atr = ta.atr(h, lw, c, length=14)
        atr_rolling = atr.rolling(20).mean()
        atr_ratio = (atr / atr_rolling).fillna(1.0).values
        adx_df = ta.adx(h, lw, c, length=14)
        adx = (adx_df.filter(like="ADX").iloc[:, 0] / 100.0).fillna(0.25).values

        return np.column_stack([returns, atr_ratio, adx])

    def fit(self, h1_df: pd.DataFrame) -> HMMRegimeDetector:
        """Fit HMM. Pass ONLY training-period H1 data to avoid data leakage."""
        x = self._extract_features(h1_df)

        model = hmm.GaussianHMM(
            n_components=self.N_COMPONENTS,
            covariance_type="full",
            n_iter=self.N_ITER,
            random_state=42,
        )
        model.fit(x)
        self._model = model

        # Assign semantic labels by sorting raw states by their mean ADX (col 2)
        raw_states = model.predict(x)
        mean_adx = {
            s: x[raw_states == s, 2].mean() if (raw_states == s).any() else 0.0
            for s in range(self.N_COMPONENTS)
        }
        sorted_by_adx = sorted(mean_adx, key=lambda s: mean_adx[s], reverse=True)
        self._state_map = {raw: semantic for semantic, raw in enumerate(sorted_by_adx)}

        for raw, semantic in self._state_map.items():
            log.info(
                f"HMM state {raw} -> {STATE_NAMES[semantic]} "
                f"(mean ADX={mean_adx[raw]:.3f})"
            )
        return self

    def predict(self, h1_df: pd.DataFrame) -> np.ndarray:
        """Predict regime state (0/1/2) for each H1 bar."""
        if self._model is None:
            raise RuntimeError("HMMRegimeDetector not fitted -- call fit() first")
        x = self._extract_features(h1_df)
        raw = self._model.predict(x)
        return np.array([self._state_map[s] for s in raw], dtype=int)

    def predict_confidence(self, h1_df: pd.DataFrame) -> np.ndarray:
        """Return max posterior probability for each H1 bar."""
        if self._model is None:
            raise RuntimeError("HMMRegimeDetector not fitted -- call fit() first")
        x = self._extract_features(h1_df)
        _, posteriors = self._model.score_samples(x)
        return posteriors.max(axis=1)

    def predict_with_confidence(
        self, h1_df: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (states, confidences) in a single forward pass."""
        if self._model is None:
            raise RuntimeError("HMMRegimeDetector not fitted -- call fit() first")
        x = self._extract_features(h1_df)
        raw = self._model.predict(x)
        _, posteriors = self._model.score_samples(x)
        states = np.array([self._state_map[s] for s in raw], dtype=int)
        return states, posteriors.max(axis=1)

    def save(self, path: str | Path) -> None:
        """Persist model to disk via pickle."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self._model, "state_map": self._state_map}, f)
        log.info(f"HMM model saved to {path}")

    @classmethod
    def load(cls, path: str | Path) -> HMMRegimeDetector:
        """Load a previously saved model."""
        with open(path, "rb") as f:  # noqa: S301
            data = pickle.load(f)  # noqa: S301
        det = cls()
        det._model = data["model"]
        det._state_map = data["state_map"]
        log.info(f"HMM model loaded from {path}")
        return det


def add_regime_features(
    m15_features: pd.DataFrame,
    h1_df: pd.DataFrame,
    detector: HMMRegimeDetector,
) -> pd.DataFrame:
    """Add 4 regime columns to a M15 features DataFrame.

    Columns added: regime_trending, regime_ranging, regime_volatile, regime_confidence

    Uses the same shift(1) anti-lookahead strategy as FeatureEngine._multi_timeframe:
    H1 bar at timestamp T is visible only after T+1h.
    """
    states, confidences = detector.predict_with_confidence(h1_df)

    h1_regime = pd.DataFrame({
        "timestamp": pd.to_datetime(h1_df["timestamp"].values, utc=True),
        "hmm_state": states.astype(float),
        "regime_confidence": confidences,
    })

    # Shift: H1 bar at T available only after T+1h
    h1_regime["hmm_state"] = h1_regime["hmm_state"].shift(1)
    h1_regime["regime_confidence"] = h1_regime["regime_confidence"].shift(1)

    # Merge into M15 (most recent complete H1 bar <= M15 timestamp)
    result = pd.merge_asof(
        m15_features.sort_values("timestamp"),
        h1_regime.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
    )

    # One-hot encode HMM state
    result["regime_trending"] = (result["hmm_state"] == 0).astype(float)
    result["regime_ranging"] = (result["hmm_state"] == 1).astype(float)
    result["regime_volatile"] = (result["hmm_state"] == 2).astype(float)

    # NaN rows (no H1 bar available yet) -> keep NaN in all regime cols
    nan_mask = result["hmm_state"].isna()
    result.loc[nan_mask, ["regime_trending", "regime_ranging", "regime_volatile"]] = np.nan

    result = result.drop(columns=["hmm_state"])
    return result.reset_index(drop=True)
