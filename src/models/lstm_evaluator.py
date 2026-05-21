"""Evaluate a trained LSTMSignalModel on a dataset.

Returns accuracy, per-class F1, confusion matrix, and sample count.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset

from src.utils.logging import get_logger

log = get_logger(__name__)

LABEL_NAMES = ["FLAT", "UP", "DOWN"]


def evaluate_model(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    batch_size: int = 512,
) -> dict:
    """Evaluate model on a dataset. Returns metrics dict.

    Args:
        model:      trained LSTMSignalModel
        dataset:    LSTMWindowDataset to evaluate on
        device:     torch.device
        batch_size: inference batch size

    Returns:
        dict with keys: accuracy, f1_macro, f1_flat, f1_up, f1_down,
                        confusion_matrix, n_samples, classification_report
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(y.numpy().tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)

    report = classification_report(
        y_true, y_pred,
        target_names=LABEL_NAMES,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])

    metrics = {
        "accuracy": float(report["accuracy"]),
        "f1_macro": float(report["macro avg"]["f1-score"]),
        "f1_flat": float(report["FLAT"]["f1-score"]),
        "f1_up": float(report["UP"]["f1-score"]),
        "f1_down": float(report["DOWN"]["f1-score"]),
        "precision_macro": float(report["macro avg"]["precision"]),
        "recall_macro": float(report["macro avg"]["recall"]),
        "confusion_matrix": cm.tolist(),
        "n_samples": int(len(y_true)),
        "classification_report": report,
    }

    n = metrics["n_samples"]
    acc = metrics["accuracy"]
    f1m = metrics["f1_macro"]
    ff, fu, fd = metrics["f1_flat"], metrics["f1_up"], metrics["f1_down"]
    log.info(
        f"Eval: n={n} | acc={acc:.4f} | f1_macro={f1m:.4f} | f1(F/U/D)={ff:.3f}/{fu:.3f}/{fd:.3f}"
    )
    return metrics
