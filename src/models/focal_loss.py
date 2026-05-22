"""Focal Loss for multi-class classification (PyTorch).

Focal Loss downweights easy examples, forcing the model to focus on hard ones.
Gamma=2 is the standard recommendation for moderate class imbalance.
With gamma=0, Focal Loss reduces to standard CrossEntropyLoss.
Supports optional per-class weights to handle class imbalance.

Reference: Lin et al., "Focal Loss for Dense Object Detection" (2017)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal Loss: FL(p_t) = -(1 - p_t)^gamma * log(p_t).

    Args:
        gamma:     focusing parameter (0 = standard CE, 2 = recommended default)
        weight:    optional per-class weight tensor of shape (n_classes,).
                   Passed to F.cross_entropy. Upweights minority classes.
        reduction: 'mean' or 'sum'
    """

    def __init__(
        self,
        gamma: float = 2.0,
        weight: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        if gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {gamma}")
        self.gamma = gamma
        self.reduction = reduction
        # Register as buffer so it moves with .to(device)
        if weight is not None:
            self.register_buffer("weight", weight.float())
        else:
            self.weight: torch.Tensor | None = None

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss.

        Args:
            inputs:  (N, C) logits (raw, pre-softmax)
            targets: (N,) class indices, dtype=long

        Returns:
            Scalar loss tensor.
        """
        ce_loss = F.cross_entropy(inputs, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-ce_loss)  # p_t: probability of the correct class
        focal = (1.0 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal.mean()
        if self.reduction == "sum":
            return focal.sum()
        return focal  # 'none'
