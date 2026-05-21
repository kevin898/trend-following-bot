"""Sliding-window dataset for LSTM training.

Loads the Phase 2 feature Parquet, applies RobustScaler (fit on train only),
and yields (window_tensor, label) pairs.

Window shape: (seq_len=60, n_features=48)
Label: torch.long {0=FLAT, 1=UP, 2=DOWN}

Leakage rule: scaler.fit() is called ONLY on training rows [0:train_end_idx].
Val and test rows are transformed with the already-fitted scaler.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import RobustScaler
from torch.utils.data import Dataset

from src.utils.logging import get_logger

log = get_logger(__name__)

SEQ_LEN: int = 60


class LSTMWindowDataset(Dataset):
    """Sliding-window dataset over a pre-scaled feature matrix.

    Args:
        features: ndarray of shape (N, n_features), already scaled
        labels:   ndarray of shape (N,), float -- may contain NaN at end
        seq_len:  window size in bars (default 60)
    """

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        seq_len: int = SEQ_LEN,
    ) -> None:
        self.seq_len = seq_len
        self.features = features.astype(np.float32)
        self.labels = labels

        # Window i uses features[i : i+seq_len] and label[i+seq_len-1]
        valid: list[int] = []
        for i in range(len(features) - seq_len + 1):
            lbl = labels[i + seq_len - 1]
            if not np.isnan(lbl):
                valid.append(i)
        self.valid_indices = valid
        log.info(f"LSTMWindowDataset: {len(valid)} windows from {len(features)} rows")

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        i = self.valid_indices[idx]
        x = torch.from_numpy(self.features[i : i + self.seq_len])
        y = torch.tensor(int(self.labels[i + self.seq_len - 1]), dtype=torch.long)
        return x, y


def load_split_datasets(
    parquet_path: str | Path,
    split_info_path: str | Path,
    scaler_path: str | Path | None = None,
    seq_len: int = SEQ_LEN,
) -> tuple[LSTMWindowDataset, LSTMWindowDataset, LSTMWindowDataset, RobustScaler]:
    """Load feature Parquet, fit scaler on train split, return three datasets.

    Args:
        parquet_path:    path to XAUUSDm_features.parquet
        split_info_path: path to split_info.json
        scaler_path:     if given, pickle the fitted scaler here
        seq_len:         LSTM window length (default 60)

    Returns:
        (train_ds, val_ds, test_ds, fitted_scaler)
    """
    df = pd.read_parquet(parquet_path)
    with open(split_info_path) as f:
        split_info = json.load(f)

    feature_cols: list[str] = split_info["feature_cols"]  # 48 names
    train_end: int = split_info["train_end_idx"]
    val_end: int = split_info["val_end_idx"]

    n_rows = len(df)
    if not (0 < train_end < val_end <= n_rows):
        raise ValueError(
            f"Invalid split boundaries: train_end={train_end}, val_end={val_end}, "
            f"n_rows={n_rows}. Expected 0 < train_end < val_end <= n_rows."
        )

    raw = df[feature_cols].values.astype(np.float32)
    labels = df["label"].values  # float64, NaN at tail

    # Fit scaler on train rows only -- critical for leakage prevention
    scaler = RobustScaler()
    raw[:train_end] = scaler.fit_transform(raw[:train_end])
    raw[train_end:] = scaler.transform(raw[train_end:])
    log.info(f"RobustScaler fitted on {train_end} train rows")

    if scaler_path is not None:
        scaler_path = Path(scaler_path)
        scaler_path.parent.mkdir(parents=True, exist_ok=True)
        with open(scaler_path, "wb") as f:
            pickle.dump(scaler, f)
        log.info(f"Scaler saved to {scaler_path}")

    train_ds = LSTMWindowDataset(raw[:train_end], labels[:train_end], seq_len)
    val_ds = LSTMWindowDataset(raw[train_end:val_end], labels[train_end:val_end], seq_len)
    test_ds = LSTMWindowDataset(raw[val_end:], labels[val_end:], seq_len)

    log.info(
        f"Dataset splits: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}"
    )
    return train_ds, val_ds, test_ds, scaler
