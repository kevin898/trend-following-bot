"""LSTM Signal Model -- predicts UP/FLAT/DOWN probabilities from 60-bar windows.

Architecture (per spec section 4.1):
    Input: (batch, seq_len=60, n_features=48)
    LSTM Layer 1: 128 units, return_sequences=True, Dropout 0.2
    LSTM Layer 2:  64 units, return_sequences=False, Dropout 0.2
    Dense: 32 units, ReLU + Dropout 0.3
    Output: 3 units, Softmax -> [P(UP), P(FLAT), P(DOWN)]

Notes:
    - forward() returns logits (no softmax) for use with FocalLoss
    - predict_proba() applies softmax for inference
    - Designed for CPU-only training (no CUDA assumptions)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LSTMSignalModel(nn.Module):
    """2-layer LSTM classifier for market direction signals.

    Args:
        input_size:    number of input features (default 48)
        hidden1:       units in first LSTM layer (default 128)
        hidden2:       units in second LSTM layer (default 64)
        dense_units:   units in dense hidden layer (default 32)
        dropout:       dropout rate after each LSTM layer (default 0.2)
        dense_dropout: dropout rate after dense layer (default 0.3)
        n_classes:     number of output classes (default 3: FLAT/UP/DOWN)
    """

    def __init__(
        self,
        input_size: int = 48,
        hidden1: int = 128,
        hidden2: int = 64,
        dense_units: int = 32,
        dropout: float = 0.2,
        dense_dropout: float = 0.3,
        n_classes: int = 3,
    ) -> None:
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden1, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden1, hidden2, batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden2, dense_units)
        self.act = nn.ReLU()
        self.drop3 = nn.Dropout(dense_dropout)
        self.fc2 = nn.Linear(dense_units, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: (batch, seq_len, n_features) float tensor

        Returns:
            logits: (batch, n_classes) -- raw scores, no softmax applied
        """
        out, _ = self.lstm1(x)           # (batch, seq, hidden1)
        out = self.drop1(out)
        out, _ = self.lstm2(out)         # (batch, seq, hidden2)
        out = self.drop2(out[:, -1, :])  # last timestep: (batch, hidden2)
        out = self.act(self.fc1(out))    # (batch, dense)
        out = self.drop3(out)
        return self.fc2(out)             # (batch, n_classes) logits

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return class probabilities (softmax applied).

        Args:
            x: (batch, seq_len, n_features)

        Returns:
            probs: (batch, n_classes) in [0, 1], rows sum to 1
        """
        self.eval()
        with torch.no_grad():
            return torch.softmax(self.forward(x), dim=-1)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return predicted class indices {0, 1, 2}."""
        return self.predict_proba(x).argmax(dim=-1)
