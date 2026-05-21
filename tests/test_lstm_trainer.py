"""Tests for src/models/lstm_trainer.py."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.lstm_dataset import LSTMWindowDataset
from src.models.lstm_model import LSTMSignalModel
from src.models.lstm_trainer import LSTMTrainer, TrainConfig


def _make_tiny_dataset(n: int = 200, seed: int = 42) -> LSTMWindowDataset:
    rng = np.random.default_rng(seed)
    feats = rng.normal(0, 1, (n, 48)).astype(np.float32)
    labels = rng.integers(0, 3, n).astype(float)
    return LSTMWindowDataset(feats, labels, seq_len=60)


@pytest.fixture
def tiny_model():
    return LSTMSignalModel(input_size=48, hidden1=16, hidden2=8, dense_units=8)


@pytest.fixture
def tiny_config():
    return TrainConfig(max_epochs=3, patience=5, batch_size=32, lr=1e-3, num_workers=0)


def test_trainer_runs_without_error(tiny_model, tiny_config, tmp_path):
    train_ds = _make_tiny_dataset(200)
    val_ds = _make_tiny_dataset(100, seed=99)
    trainer = LSTMTrainer(
        tiny_model, tiny_config, device=torch.device("cpu"), checkpoint_dir=tmp_path
    )
    history = trainer.fit(train_ds, val_ds)
    assert "train_loss" in history
    assert len(history["train_loss"]) >= 1


def test_history_has_correct_keys(tiny_model, tiny_config, tmp_path):
    train_ds = _make_tiny_dataset(200)
    val_ds = _make_tiny_dataset(100, seed=99)
    trainer = LSTMTrainer(
        tiny_model, tiny_config, device=torch.device("cpu"), checkpoint_dir=tmp_path
    )
    history = trainer.fit(train_ds, val_ds)
    assert set(history.keys()) == {"train_loss", "val_loss", "val_acc"}
    assert len(history["train_loss"]) == len(history["val_loss"])


def test_best_checkpoint_saved(tiny_model, tiny_config, tmp_path):
    train_ds = _make_tiny_dataset(200)
    val_ds = _make_tiny_dataset(100, seed=99)
    trainer = LSTMTrainer(
        tiny_model, tiny_config, device=torch.device("cpu"), checkpoint_dir=tmp_path
    )
    trainer.fit(train_ds, val_ds)
    assert (tmp_path / "best_model.pt").exists()


def test_early_stopping_triggers(tmp_path):
    """With patience=1 and random data, should stop before max_epochs=20."""
    model = LSTMSignalModel(input_size=48, hidden1=8, hidden2=4, dense_units=4)
    config = TrainConfig(max_epochs=20, patience=1, batch_size=32, num_workers=0)
    train_ds = _make_tiny_dataset(200)
    val_ds = _make_tiny_dataset(100, seed=99)
    trainer = LSTMTrainer(model, config, device=torch.device("cpu"), checkpoint_dir=tmp_path)
    history = trainer.fit(train_ds, val_ds)
    assert len(history["train_loss"]) < 20


def test_model_can_overfit_tiny_dataset(tmp_path):
    """Model should achieve > 40% accuracy on a learnable pattern."""
    torch.manual_seed(42)
    np.random.seed(42)
    n = 300
    feats = np.random.randn(n, 48).astype(np.float32)
    labels = (feats[:, 0] > 0).astype(float)  # deterministic pattern
    train_ds = LSTMWindowDataset(feats[:200], labels[:200], seq_len=10)
    val_ds = LSTMWindowDataset(feats[200:], labels[200:], seq_len=10)

    model = LSTMSignalModel(input_size=48, hidden1=32, hidden2=16, dense_units=16)
    config = TrainConfig(max_epochs=15, patience=15, batch_size=32, num_workers=0)
    trainer = LSTMTrainer(model, config, device=torch.device("cpu"), checkpoint_dir=tmp_path)
    history = trainer.fit(train_ds, val_ds)
    assert history["val_acc"][-1] > 0.40
