"""Train LSTM Signal Model on XAUUSDm feature data.

Usage:
    python scripts/train_lstm.py
    python scripts/train_lstm.py --epochs 50 --patience 8 --batch-size 128
    python scripts/train_lstm.py --dry-run  # smoke test with 2 epochs

Output (in data/models/registry/):
    lstm_vN_YYYYMMDD_HHMMSS/
        model.pt, scaler.pkl, metadata.json
    champion.json  (updated if new model is best)

Training time: ~1-2h on modern CPU (100 epochs, 63k windows, batch=256).
Run overnight: python scripts/train_lstm.py > logs/train_lstm.log 2>&1
"""
from __future__ import annotations

import json
from pathlib import Path

import click
import torch

from src.models.lstm_dataset import load_split_datasets
from src.models.lstm_evaluator import evaluate_model
from src.models.lstm_model import LSTMSignalModel
from src.models.lstm_trainer import LSTMTrainer, TrainConfig
from src.models.model_registry import ModelRegistry
from src.utils.logging import get_logger, setup_logging

log = get_logger(__name__)

DEFAULT_PARQUET = "data/processed/XAUUSDm_features.parquet"
DEFAULT_SPLIT_INFO = "data/processed/split_info.json"
DEFAULT_REGISTRY = "data/models/registry"
CHECKPOINT_DIR = "data/models/checkpoints"


@click.command()
@click.option("--parquet", default=DEFAULT_PARQUET, show_default=True, type=click.Path())
@click.option("--split-info", default=DEFAULT_SPLIT_INFO, show_default=True, type=click.Path())
@click.option("--registry-dir", default=DEFAULT_REGISTRY, show_default=True, type=click.Path())
@click.option("--epochs", default=100, show_default=True, type=int)
@click.option("--patience", default=10, show_default=True, type=int)
@click.option("--batch-size", default=256, show_default=True, type=int)
@click.option("--lr", default=1e-3, show_default=True, type=float)
@click.option("--hidden1", default=128, show_default=True, type=int, help="LSTM layer 1 units")
@click.option("--hidden2", default=64, show_default=True, type=int, help="LSTM layer 2 units")
@click.option("--dense", default=32, show_default=True, type=int, help="Dense layer units")
@click.option(
    "--weight-up", default=3.0, show_default=True, type=float,
    help="Class weight for UP signal (label=1)",
)
@click.option(
    "--weight-down", default=2.0, show_default=True, type=float,
    help="Class weight for DOWN signal (label=2)",
)
@click.option(
    "--dry-run", is_flag=True, default=False,
    help="Quick smoke test: 2 epochs, tiny subset",
)
def cli(
    parquet: str,
    split_info: str,
    registry_dir: str,
    epochs: int,
    patience: int,
    batch_size: int,
    lr: float,
    hidden1: int,
    hidden2: int,
    dense: int,
    weight_up: float,
    weight_down: float,
    dry_run: bool,
) -> None:
    """Train LSTM signal model and save to model registry."""
    setup_logging()
    device = torch.device("cpu")
    log.info(f"Device: {device} | dry_run={dry_run}")
    log.info(f"Class weights: FLAT=1.0, UP={weight_up}, DOWN={weight_down}")

    # 1. Load datasets + fit scaler
    log.info("Loading datasets...")
    scaler_path = Path(CHECKPOINT_DIR) / "scaler.pkl"
    train_ds, val_ds, test_ds, scaler = load_split_datasets(
        parquet_path=parquet,
        split_info_path=split_info,
        scaler_path=scaler_path,
    )

    if dry_run:
        from torch.utils.data import Subset
        train_ds = Subset(train_ds, list(range(min(500, len(train_ds)))))
        val_ds = Subset(val_ds, list(range(min(200, len(val_ds)))))
        epochs = 2
        patience = 2
        log.info("DRY RUN: using 500 train / 200 val samples, 2 epochs")

    log.info(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    # 2. Build model
    model = LSTMSignalModel(
        input_size=48, hidden1=hidden1, hidden2=hidden2, dense_units=dense
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"Model: LSTM({hidden1})-LSTM({hidden2})-Dense({dense})-3 | params={n_params}")

    # 3. Train
    config = TrainConfig(
        max_epochs=epochs,
        patience=patience,
        batch_size=batch_size,
        lr=lr,
        num_workers=0,
        class_weights=[1.0, weight_up, weight_down],
    )
    trainer = LSTMTrainer(model, config, device=device, checkpoint_dir=CHECKPOINT_DIR)
    log.info("Starting training...")
    history = trainer.fit(train_ds, val_ds)

    best_val_loss = min(history["val_loss"])
    best_val_acc = max(history["val_acc"])
    log.info(f"Training done. best_val_loss={best_val_loss:.4f} best_val_acc={best_val_acc:.4f}")

    # 4. Evaluate on val + test
    log.info("Evaluating on validation set...")
    val_metrics = evaluate_model(model, val_ds, device=device)

    log.info("Evaluating on test set...")
    test_metrics = evaluate_model(model, test_ds, device=device)

    # 5. Print summary
    _print_summary(val_metrics, test_metrics, len(history["train_loss"]))

    # 6. Save to registry
    registry = ModelRegistry(registry_dir)
    all_metrics = {
        "val_loss": best_val_loss,
        "val_acc": val_metrics["accuracy"],
        "val_f1_macro": val_metrics["f1_macro"],
        "val_f1_up": val_metrics["f1_up"],
        "val_f1_down": val_metrics["f1_down"],
        "test_acc": test_metrics["accuracy"],
        "test_f1_macro": test_metrics["f1_macro"],
        "epochs_trained": len(history["train_loss"]),
    }
    version_dir = registry.save(
        model, scaler, all_metrics,
        extra_metadata={
            "split_info": str(split_info),
            "parquet": str(parquet),
        },
    )

    # 7. Auto-promote if better than current champion
    champ_dir = registry.get_champion_dir()
    should_promote = True
    if champ_dir and champ_dir.exists():
        champ_meta = json.loads((champ_dir / "metadata.json").read_text())
        champ_f1 = champ_meta.get("metrics", {}).get("val_f1_macro", 0.0)
        new_f1 = val_metrics["f1_macro"]
        if new_f1 > champ_f1:
            log.info(f"New champion: f1_macro {new_f1:.4f} > current {champ_f1:.4f}")
        else:
            log.info(f"Not promoting: f1_macro {new_f1:.4f} <= current {champ_f1:.4f}")
            should_promote = False

    if should_promote:
        registry.promote_champion(version_dir)

    log.info(f"Done. Model saved to {version_dir}")


def _print_summary(val_metrics: dict, test_metrics: dict, epochs: int) -> None:
    """Print a formatted metrics summary."""
    log.info("=" * 60)
    log.info("TRAINING SUMMARY")
    log.info("=" * 60)
    log.info(f"Epochs trained:       {epochs}")
    log.info(f"Val  accuracy:        {val_metrics['accuracy']:.4f}")
    log.info(f"Val  F1 macro:        {val_metrics['f1_macro']:.4f}")
    vf, vu, vd = val_metrics["f1_flat"], val_metrics["f1_up"], val_metrics["f1_down"]
    log.info(f"Val  F1 (F/U/D):      {vf:.3f} / {vu:.3f} / {vd:.3f}")
    log.info("-" * 60)
    log.info(f"Test accuracy:        {test_metrics['accuracy']:.4f}")
    log.info(f"Test F1 macro:        {test_metrics['f1_macro']:.4f}")
    tf, tu, td = test_metrics["f1_flat"], test_metrics["f1_up"], test_metrics["f1_down"]
    log.info(f"Test F1 (F/U/D):      {tf:.3f} / {tu:.3f} / {td:.3f}")
    log.info("=" * 60)
    log.info("Confusion matrix (val) rows=true, cols=pred [FLAT UP DOWN]:")
    for row in val_metrics["confusion_matrix"]:
        log.info(f"  {row}")
    log.info("=" * 60)


if __name__ == "__main__":
    cli()
