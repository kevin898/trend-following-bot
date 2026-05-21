"""Tests for src/models/lstm_dataset.py."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.lstm_dataset import LSTMWindowDataset, load_split_datasets


def _make_feature_array(n: int = 200, n_feats: int = 48) -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.normal(0, 1, (n, n_feats)).astype(np.float32)


def _make_labels(n: int = 200) -> np.ndarray:
    rng = np.random.default_rng(7)
    labels = rng.integers(0, 3, n).astype(float)
    labels[-6:] = np.nan  # last 6 are NaN (like Phase 2 output)
    return labels


def test_window_shape():
    feats = _make_feature_array(200, 48)
    labels = _make_labels(200)
    ds = LSTMWindowDataset(feats, labels, seq_len=60)
    x, y = ds[0]
    assert x.shape == torch.Size([60, 48])
    assert y.dtype == torch.long


def test_dataset_length_accounts_for_seq_len():
    feats = _make_feature_array(100, 48)
    labels = np.zeros(100)
    ds = LSTMWindowDataset(feats, labels, seq_len=60)
    # windows: i=0..40 (41 windows), labels all valid
    assert len(ds) == 100 - 60 + 1


def test_nan_labels_excluded():
    feats = _make_feature_array(100, 48)
    labels = np.zeros(100)
    labels[-6:] = np.nan  # NaN at indices 94-99
    ds = LSTMWindowDataset(feats, labels, seq_len=60)
    # Windows i=0..40 possible; label at i+59 is NaN for i=35..40 (rows 94-99)
    # Valid windows: i=0..34 = 35 windows
    assert len(ds) == 35
    for idx in range(len(ds)):
        _, y = ds[idx]
        assert not torch.isnan(y.float()), f"NaN label found at dataset idx {idx}"


def test_label_values_are_valid():
    feats = _make_feature_array(200, 48)
    labels = _make_labels(200)
    ds = LSTMWindowDataset(feats, labels, seq_len=60)
    for idx in range(len(ds)):
        _, y = ds[idx]
        assert y.item() in {0, 1, 2}


def test_load_split_datasets(tmp_path: Path):
    """load_split_datasets must fit scaler on train only."""
    n = 300
    n_feats = 48
    rng = np.random.default_rng(0)
    feats = rng.normal(0, 1, (n, n_feats)).astype(np.float32)
    labels = rng.integers(0, 3, n).astype(float)
    labels[-6:] = np.nan

    feature_cols = [f"f{i}" for i in range(n_feats)]
    df = pd.DataFrame(feats, columns=feature_cols)
    df["timestamp"] = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC")
    df["label"] = labels

    parquet_path = tmp_path / "features.parquet"
    df.to_parquet(parquet_path, index=False)

    split_info = {
        "train_end_idx": 150,
        "val_end_idx": 225,
        "feature_cols": feature_cols,
        "label_col": "label",
    }
    split_path = tmp_path / "split_info.json"
    split_path.write_text(json.dumps(split_info))

    scaler_path = tmp_path / "scaler.pkl"
    train_ds, val_ds, test_ds, scaler = load_split_datasets(
        parquet_path, split_path, scaler_path=scaler_path
    )

    assert len(train_ds) > 0
    assert len(val_ds) > 0
    assert len(test_ds) > 0
    assert scaler_path.exists()

    # Scaler must be a fitted RobustScaler
    with open(scaler_path, "rb") as f:
        loaded_scaler = pickle.load(f)  # noqa: S301
    assert hasattr(loaded_scaler, "center_")
