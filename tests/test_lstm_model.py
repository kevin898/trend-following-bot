"""Tests for src/models/lstm_model.py."""
from __future__ import annotations

import pytest
import torch

from src.models.lstm_model import LSTMSignalModel


@pytest.fixture
def model():
    return LSTMSignalModel(input_size=48, hidden1=128, hidden2=64, dense_units=32)


def test_forward_output_shape(model):
    x = torch.randn(4, 60, 48)  # batch=4, seq=60, features=48
    logits = model(x)
    assert logits.shape == torch.Size([4, 3])


def test_forward_single_sample(model):
    x = torch.randn(1, 60, 48)
    logits = model(x)
    assert logits.shape == torch.Size([1, 3])


def test_predict_proba_sums_to_one(model):
    model.eval()
    x = torch.randn(8, 60, 48)
    probs = model.predict_proba(x)
    assert probs.shape == torch.Size([8, 3])
    row_sums = probs.sum(dim=-1)
    torch.testing.assert_close(row_sums, torch.ones(8), atol=1e-5, rtol=0)


def test_predict_returns_class_indices(model):
    model.eval()
    x = torch.randn(16, 60, 48)
    preds = model.predict(x)
    assert preds.shape == torch.Size([16])
    assert set(preds.tolist()).issubset({0, 1, 2})


def test_model_is_deterministic_in_eval_mode(model):
    model.eval()
    x = torch.randn(4, 60, 48)
    out1 = model.predict_proba(x)
    out2 = model.predict_proba(x)
    torch.testing.assert_close(out1, out2)


def test_gradient_flows_through_model():
    model = LSTMSignalModel()
    x = torch.randn(4, 60, 48)
    y = torch.tensor([0, 1, 2, 1])
    logits = model(x)
    loss = torch.nn.functional.cross_entropy(logits, y)
    loss.backward()
    # At least one parameter must have a non-zero gradient
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad
