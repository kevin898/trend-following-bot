"""LSTM training loop with AdamW, CosineAnnealingLR, and EarlyStopping.

Usage:
    config = TrainConfig()
    trainer = LSTMTrainer(model, config, device=torch.device("cpu"), checkpoint_dir="ckpt/")
    history = trainer.fit(train_dataset, val_dataset)
    # Best weights auto-loaded after training
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.models.focal_loss import FocalLoss
from src.utils.logging import get_logger

log = get_logger(__name__)


@dataclass
class TrainConfig:
    """Hyper-parameters for LSTM training (spec section 4.2)."""

    max_epochs: int = 100
    patience: int = 10
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    focal_gamma: float = 2.0
    class_weights: list[float] | None = None  # per-class weights [FLAT, UP, DOWN]
    grad_clip: float = 1.0
    num_workers: int = 0
    seed: int = 42


class LSTMTrainer:
    """Trains LSTMSignalModel with AdamW + CosineAnnealingLR + EarlyStopping.

    After fit(), the model weights are restored to the best checkpoint
    (lowest validation loss).

    Args:
        model:          LSTMSignalModel instance
        config:         TrainConfig
        device:         torch.device (use cpu for VPS)
        checkpoint_dir: directory to save best_model.pt
    """

    def __init__(
        self,
        model: nn.Module,
        config: TrainConfig,
        device: torch.device,
        checkpoint_dir: str | Path,
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        torch.manual_seed(config.seed)

        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
        )
        weight_tensor = (
            torch.tensor(config.class_weights, dtype=torch.float32).to(device)
            if config.class_weights is not None
            else None
        )
        self.criterion = FocalLoss(gamma=config.focal_gamma, weight=weight_tensor)
        self.history: dict[str, list[float]] = {
            "train_loss": [], "val_loss": [], "val_acc": []
        }

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad()
            logits = self.model(x)
            loss = self.criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.config.grad_clip
            )
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / max(len(loader), 1)

    def _eval_epoch(self, loader: DataLoader) -> tuple[float, float]:
        self.model.eval()
        total_loss = 0.0
        correct = 0
        n = 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)
                logits = self.model(x)
                total_loss += self.criterion(logits, y).item()
                correct += (logits.argmax(1) == y).sum().item()
                n += len(y)
        return total_loss / max(len(loader), 1), correct / max(n, 1)

    def fit(self, train_ds: Dataset, val_ds: Dataset) -> dict[str, list[float]]:
        """Train the model. Returns training history.

        Args:
            train_ds: training LSTMWindowDataset
            val_ds:   validation LSTMWindowDataset

        Returns:
            history dict with keys: train_loss, val_loss, val_acc
        """
        train_loader = DataLoader(
            train_ds,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=self.config.max_epochs
        )

        best_val_loss = float("inf")
        best_epoch = 0
        no_improve = 0
        ckpt_path = self.checkpoint_dir / "best_model.pt"

        for epoch in range(1, self.config.max_epochs + 1):
            train_loss = self._train_epoch(train_loader)
            val_loss, val_acc = self._eval_epoch(val_loader)
            scheduler.step()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            log.info(
                f"Epoch {epoch:3d}/{self.config.max_epochs}"
                f" | train_loss={train_loss:.4f}"
                f" | val_loss={val_loss:.4f}"
                f" | val_acc={val_acc:.4f}"
            )

            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_epoch = epoch
                no_improve = 0
                torch.save(self.model.state_dict(), ckpt_path)
            else:
                no_improve += 1
                if no_improve >= self.config.patience:
                    log.info(
                        f"Early stopping at epoch {epoch}"
                        f" (best={best_epoch}, val_loss={best_val_loss:.4f})"
                    )
                    break

        # Restore best weights
        self.model.load_state_dict(
            torch.load(ckpt_path, weights_only=True, map_location=self.device)
        )
        log.info(f"Training complete. Best val_loss={best_val_loss:.4f} at epoch {best_epoch}")
        return self.history
