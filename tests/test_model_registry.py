"""Tests for src/models/model_registry.py and src/models/lstm_evaluator.py."""
from __future__ import annotations

import json

import numpy as np
import torch

from src.models.lstm_dataset import LSTMWindowDataset
from src.models.lstm_evaluator import evaluate_model
from src.models.lstm_model import LSTMSignalModel
from src.models.model_registry import ModelRegistry


def _make_tiny_model() -> LSTMSignalModel:
    return LSTMSignalModel(input_size=48, hidden1=8, hidden2=4, dense_units=4)


def _make_tiny_dataset(n: int = 150) -> LSTMWindowDataset:
    rng = np.random.default_rng(42)
    feats = rng.normal(0, 1, (n, 48)).astype(np.float32)
    labels = rng.integers(0, 3, n).astype(float)
    return LSTMWindowDataset(feats, labels, seq_len=60)


def _make_fitted_scaler():
    from sklearn.preprocessing import RobustScaler
    scaler = RobustScaler()
    scaler.fit(np.random.randn(100, 48))
    return scaler


# -- ModelRegistry tests --

def test_save_creates_version_directory(tmp_path):
    registry = ModelRegistry(tmp_path)
    version_dir = registry.save(_make_tiny_model(), _make_fitted_scaler(),
                                {"val_loss": 0.5, "val_acc": 0.55, "f1_macro": 0.50},
                                version_tag="v1_test")
    assert version_dir.exists()
    assert (version_dir / "model.pt").exists()
    assert (version_dir / "scaler.pkl").exists()
    assert (version_dir / "metadata.json").exists()


def test_save_metadata_contains_required_fields(tmp_path):
    registry = ModelRegistry(tmp_path)
    version_dir = registry.save(_make_tiny_model(), _make_fitted_scaler(),
                                {"val_loss": 0.5, "val_acc": 0.55, "f1_macro": 0.50},
                                version_tag="v1_test")
    metadata = json.loads((version_dir / "metadata.json").read_text())
    assert "version" in metadata
    assert "train_date" in metadata
    assert "metrics" in metadata
    assert metadata["metrics"]["val_acc"] == 0.55


def test_load_returns_model_and_scaler(tmp_path):
    registry = ModelRegistry(tmp_path)
    version_dir = registry.save(_make_tiny_model(), _make_fitted_scaler(),
                                {"val_loss": 0.5, "val_acc": 0.55, "f1_macro": 0.50},
                                version_tag="v1_test")
    loaded_model, loaded_scaler, metadata = registry.load(version_dir)
    assert isinstance(loaded_model, LSTMSignalModel)
    assert hasattr(loaded_scaler, "center_")
    assert metadata["metrics"]["val_acc"] == 0.55


def test_load_model_produces_same_predictions(tmp_path):
    registry = ModelRegistry(tmp_path)
    model = _make_tiny_model()
    model.eval()
    version_dir = registry.save(model, _make_fitted_scaler(), {"val_loss": 0.5})
    loaded_model, _, _ = registry.load(version_dir)

    x = torch.randn(4, 60, 48)
    original_probs = model.predict_proba(x)
    loaded_probs = loaded_model.predict_proba(x)
    torch.testing.assert_close(original_probs, loaded_probs)


def test_promote_and_load_champion(tmp_path):
    registry = ModelRegistry(tmp_path)
    version_dir = registry.save(_make_tiny_model(), _make_fitted_scaler(),
                                {"val_loss": 0.4})
    registry.promote_champion(version_dir)
    champ_dir = registry.get_champion_dir()
    assert champ_dir == version_dir


# -- Evaluator tests --

def test_evaluate_model_returns_required_keys(tmp_path):
    model = _make_tiny_model()
    ds = _make_tiny_dataset(150)
    metrics = evaluate_model(model, ds, device=torch.device("cpu"))
    required_keys = {"accuracy", "f1_macro", "f1_flat", "f1_up", "f1_down",
                     "confusion_matrix", "n_samples"}
    assert required_keys.issubset(set(metrics.keys()))


def test_evaluate_model_accuracy_in_range(tmp_path):
    model = _make_tiny_model()
    ds = _make_tiny_dataset(150)
    metrics = evaluate_model(model, ds, device=torch.device("cpu"))
    assert 0.0 <= metrics["accuracy"] <= 1.0


def test_confusion_matrix_shape(tmp_path):
    model = _make_tiny_model()
    ds = _make_tiny_dataset(150)
    metrics = evaluate_model(model, ds, device=torch.device("cpu"))
    cm = metrics["confusion_matrix"]
    assert len(cm) == 3
    assert all(len(row) == 3 for row in cm)
