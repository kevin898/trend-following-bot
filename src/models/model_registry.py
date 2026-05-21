"""Versioned model registry for LSTM models.

Directory layout:
    registry_dir/
      lstm_v1_20260521_143000/
        model.pt          -- torch state_dict
        scaler.pkl        -- fitted RobustScaler
        metadata.json     -- version, train_date, metrics, model_config
      champion.json       -- {"version_dir": "lstm_v1_20260521_143000"}

Usage:
    registry = ModelRegistry("data/models/registry")
    version_dir = registry.save(model, scaler, metrics)
    registry.promote_champion(version_dir)
    loaded_model, loaded_scaler, metadata = registry.load_champion()
"""
from __future__ import annotations

import json
import pickle
from datetime import UTC, datetime
from pathlib import Path

import torch

from src.models.lstm_model import LSTMSignalModel
from src.utils.logging import get_logger

log = get_logger(__name__)


class ModelRegistry:
    """Save and load versioned LSTM models with metadata.

    Args:
        registry_dir: root directory for all model versions
    """

    def __init__(self, registry_dir: str | Path) -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self._champion_file = self.registry_dir / "champion.json"

    def save(
        self,
        model: LSTMSignalModel,
        scaler: object,
        metrics: dict,
        version_tag: str | None = None,
        extra_metadata: dict | None = None,
    ) -> Path:
        """Save model, scaler, and metadata to a new version directory.

        Returns:
            Path to the version directory
        """
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        tag = f"_{version_tag}" if version_tag else ""
        version_name = f"lstm{tag}_{ts}"
        version_dir = self.registry_dir / version_name
        version_dir.mkdir(parents=True, exist_ok=True)

        torch.save(model.state_dict(), version_dir / "model.pt")

        with open(version_dir / "scaler.pkl", "wb") as f:
            pickle.dump(scaler, f)

        metadata: dict = {
            "version": version_name,
            "train_date": ts,
            "metrics": metrics,
            "model_config": {
                "input_size": model.lstm1.input_size,
                "hidden1": model.lstm1.hidden_size,
                "hidden2": model.lstm2.hidden_size,
                "dense_units": model.fc1.out_features,
                "n_classes": model.fc2.out_features,
            },
        }
        if extra_metadata:
            metadata.update(extra_metadata)

        (version_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
        log.info("Model saved to %s", version_dir)
        return version_dir

    def load(
        self, version_dir: str | Path
    ) -> tuple[LSTMSignalModel, object, dict]:
        """Load model, scaler, and metadata from a version directory.

        Returns:
            (model, scaler, metadata)
        """
        version_dir = Path(version_dir)
        metadata = json.loads((version_dir / "metadata.json").read_text())

        cfg = metadata.get("model_config", {})
        model = LSTMSignalModel(
            input_size=cfg.get("input_size", 48),
            hidden1=cfg.get("hidden1", 128),
            hidden2=cfg.get("hidden2", 64),
            dense_units=cfg.get("dense_units", 32),
            n_classes=cfg.get("n_classes", 3),
        )
        model.load_state_dict(
            torch.load(version_dir / "model.pt", weights_only=True, map_location="cpu")
        )
        model.eval()

        with open(version_dir / "scaler.pkl", "rb") as f:  # noqa: S301
            scaler = pickle.load(f)  # noqa: S301

        log.info("Model loaded from %s", version_dir)
        return model, scaler, metadata

    def promote_champion(self, version_dir: str | Path) -> None:
        """Mark a version as the current champion."""
        version_dir = Path(version_dir)
        self._champion_file.write_text(
            json.dumps({"version_dir": str(version_dir)}, indent=2)
        )
        log.info("Champion promoted: %s", version_dir.name)

    def get_champion_dir(self) -> Path | None:
        """Return the champion version directory, or None if no champion set."""
        if not self._champion_file.exists():
            return None
        data = json.loads(self._champion_file.read_text())
        return Path(data["version_dir"])

    def load_champion(self) -> tuple[LSTMSignalModel, object, dict]:
        """Load the current champion model."""
        champ_dir = self.get_champion_dir()
        if champ_dir is None:
            raise RuntimeError("No champion model set. Run promote_champion() first.")
        return self.load(champ_dir)

    def list_versions(self) -> list[dict]:
        """List all saved versions with their metrics."""
        versions = []
        for d in sorted(self.registry_dir.iterdir()):
            meta_file = d / "metadata.json"
            if d.is_dir() and meta_file.exists():
                versions.append(json.loads(meta_file.read_text()))
        return versions
