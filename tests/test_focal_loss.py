"""Tests for src/models/focal_loss.py."""
from __future__ import annotations

import torch

from src.models.focal_loss import FocalLoss


def test_focal_loss_is_scalar():
    loss_fn = FocalLoss(gamma=2.0)
    inputs = torch.randn(8, 3)
    targets = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1])
    loss = loss_fn(inputs, targets)
    assert loss.ndim == 0  # scalar


def test_focal_loss_non_negative():
    loss_fn = FocalLoss(gamma=2.0)
    inputs = torch.randn(16, 3)
    targets = torch.randint(0, 3, (16,))
    loss = loss_fn(inputs, targets)
    assert loss.item() >= 0


def test_focal_loss_gamma0_equals_cross_entropy():
    """When gamma=0, FocalLoss == CrossEntropyLoss."""
    torch.manual_seed(42)
    inputs = torch.randn(32, 3)
    targets = torch.randint(0, 3, (32,))
    focal = FocalLoss(gamma=0.0)(inputs, targets)
    ce = torch.nn.functional.cross_entropy(inputs, targets)
    torch.testing.assert_close(focal, ce, atol=1e-5, rtol=1e-5)


def test_focal_loss_gamma2_lower_than_gamma0_for_easy_examples():
    """With gamma=2, easy examples (confident correct pred) get lower loss."""
    # Confident correct prediction
    inputs = torch.tensor([[10.0, -5.0, -5.0]])  # strongly predicts class 0
    targets = torch.tensor([0])
    loss_g0 = FocalLoss(gamma=0.0)(inputs, targets)
    loss_g2 = FocalLoss(gamma=2.0)(inputs, targets)
    assert loss_g2.item() < loss_g0.item()


def test_focal_loss_backward():
    loss_fn = FocalLoss(gamma=2.0)
    inputs = torch.randn(8, 3, requires_grad=True)
    targets = torch.randint(0, 3, (8,))
    loss = loss_fn(inputs, targets)
    loss.backward()
    assert inputs.grad is not None
    assert inputs.grad.shape == inputs.shape


def test_focal_loss_with_class_weights():
    """Class weights must upweight minority-class errors."""
    weight = torch.tensor([1.0, 3.0, 2.0])
    loss_fn_weighted = FocalLoss(gamma=2.0, weight=weight)
    loss_fn_plain = FocalLoss(gamma=2.0)

    # Input that strongly predicts FLAT (class 0) but true label is UP (class 1)
    inputs = torch.tensor([[10.0, -5.0, -5.0]])
    targets = torch.tensor([1])  # true = UP, predicted = FLAT -> error

    loss_weighted = loss_fn_weighted(inputs, targets)
    loss_plain = loss_fn_plain(inputs, targets)
    # Weighted loss must be higher (UP weight=3 > FLAT weight=1)
    assert loss_weighted.item() > loss_plain.item()
