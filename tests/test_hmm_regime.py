"""Tests for src/models/hmm_regime.py."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.feature_engine import FEATURE_NAMES
from src.models.hmm_regime import HMMRegimeDetector, add_regime_features


def _make_h1(n: int = 500, seed: int = 42) -> pd.DataFrame:
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    rng = np.random.default_rng(seed)
    prices = 2000.0 + np.cumsum(rng.normal(0, 2.0, n))
    rows = []
    for i in range(n):
        c = prices[i]
        h = c + abs(rng.normal(0, 1.5))
        lo = c - abs(rng.normal(0, 1.5))
        rows.append({
            "timestamp": base + timedelta(hours=i),
            "open": float(np.clip(c + rng.normal(0, 0.5), lo, h)),
            "high": h, "low": lo, "close": c,
            "volume": 5000, "spread": 20,
        })
    return pd.DataFrame(rows)


def _make_m15_features(n: int = 200) -> pd.DataFrame:
    """Minimal features DataFrame (timestamp + FEATURE_NAMES) for add_regime_features."""
    base = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    rng = np.random.default_rng(0)
    rows = [{"timestamp": base + timedelta(minutes=15 * i)} for i in range(n)]
    df = pd.DataFrame(rows)
    for feat in FEATURE_NAMES:
        df[feat] = rng.normal(0, 1, n)
    return df


@pytest.fixture
def fitted_detector() -> HMMRegimeDetector:
    h1 = _make_h1(500)
    det = HMMRegimeDetector()
    det.fit(h1)
    return det


@pytest.fixture
def h1_predict() -> pd.DataFrame:
    return _make_h1(200, seed=99)


def test_fit_returns_self(h1_predict):
    det = HMMRegimeDetector()
    result = det.fit(h1_predict)
    assert result is det


def test_predict_states_valid_values(fitted_detector, h1_predict):
    states = fitted_detector.predict(h1_predict)
    assert isinstance(states, np.ndarray)
    assert len(states) == len(h1_predict)
    assert set(states).issubset({0, 1, 2})


def test_predict_confidence_between_0_and_1(fitted_detector, h1_predict):
    confidences = fitted_detector.predict_confidence(h1_predict)
    assert isinstance(confidences, np.ndarray)
    assert len(confidences) == len(h1_predict)
    assert (confidences >= 0).all() and (confidences <= 1).all()


def test_predict_without_fit_raises():
    det = HMMRegimeDetector()
    h1 = _make_h1(50)
    with pytest.raises(RuntimeError, match="not fitted"):
        det.predict(h1)


def test_save_load_roundtrip(fitted_detector, h1_predict, tmp_path: Path):
    path = tmp_path / "hmm.pkl"
    fitted_detector.save(path)
    loaded = HMMRegimeDetector.load(path)
    original_states = fitted_detector.predict(h1_predict)
    loaded_states = loaded.predict(h1_predict)
    np.testing.assert_array_equal(original_states, loaded_states)


def test_add_regime_features_adds_4_columns(fitted_detector):
    h1 = _make_h1(200)
    m15_feats = _make_m15_features(200)
    result = add_regime_features(m15_feats, h1, fitted_detector)
    regime_cols = ["regime_trending", "regime_ranging", "regime_volatile", "regime_confidence"]
    for col in regime_cols:
        assert col in result.columns, f"Missing regime column: {col}"


def test_regime_one_hot_sums_to_one(fitted_detector):
    h1 = _make_h1(200)
    m15_feats = _make_m15_features(200)
    result = add_regime_features(m15_feats, h1, fitted_detector)
    one_hot_sum = (
        result["regime_trending"].fillna(0)
        + result["regime_ranging"].fillna(0)
        + result["regime_volatile"].fillna(0)
    )
    non_nan_mask = result["regime_trending"].notna()
    if non_nan_mask.any():
        np.testing.assert_allclose(
            one_hot_sum[non_nan_mask].values,
            np.ones(non_nan_mask.sum()),
            atol=1e-9,
        )


def test_regime_confidence_in_0_1(fitted_detector):
    h1 = _make_h1(200)
    m15_feats = _make_m15_features(200)
    result = add_regime_features(m15_feats, h1, fitted_detector)
    valid = result["regime_confidence"].dropna()
    assert (valid >= 0).all() and (valid <= 1).all()
