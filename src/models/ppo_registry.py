# src/models/ppo_registry.py
"""Versioned registry for PPO models (Stable-Baselines3).

Directory layout:
    registry_dir/
      ppo_v1_20260522_120000/
        model.zip         -- SB3 PPO saved model (via model.save())
        metadata.json     -- version, train_date, total_timesteps, eval_metrics
      champion.json       -- {"version_dir": "<absolute path>"}

ASCII-only strings -- no Unicode arrows or symbols (Windows UnicodeEncodeError prevention).
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from stable_baselines3 import PPO

from src.utils.logging import get_logger

log = get_logger(__name__)


class PPORegistry:
    """Save and load versioned PPO models with metadata.

    Args:
        registry_dir: root directory for all PPO version subdirectories
    """

    def __init__(self, registry_dir: str | Path) -> None:
        self.registry_dir = Path(registry_dir)
        self.registry_dir.mkdir(parents=True, exist_ok=True)
        self._champion_file = self.registry_dir / "champion.json"

    def save(
        self,
        model: PPO,
        total_timesteps: int,
        eval_metrics: dict,
        version_tag: str | None = None,
    ) -> Path:
        """Save a PPO model and its training metadata to a new version directory.

        Args:
            model:            trained SB3 PPO instance
            total_timesteps:  number of timesteps the model was trained for
            eval_metrics:     eval results dict, e.g. {"mean_reward": 0.05}
            version_tag:      optional label inserted into the directory name

        Returns:
            Path to the newly created version directory.
        """
        ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        tag = f"_{version_tag}" if version_tag else ""
        version_name = f"ppo{tag}_{ts}"
        version_dir = self.registry_dir / version_name
        version_dir.mkdir(parents=True, exist_ok=True)

        # SB3 model.save() appends .zip automatically when given a stem path
        model.save(str(version_dir / "model"))

        metadata: dict = {
            "version": version_name,
            "train_date": ts,
            "total_timesteps": total_timesteps,
            "eval_metrics": eval_metrics,
        }
        (version_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
        log.info(f"PPO model saved to {version_dir}")
        return version_dir

    def load(self, version_dir: str | Path) -> tuple[PPO, dict]:
        """Load a PPO model and its metadata from a version directory.

        The returned model has no env attached -- suitable for inference.
        Re-attach an env via model.set_env() to continue training.

        Returns:
            (model, metadata)
        """
        version_dir = Path(version_dir)
        metadata = json.loads((version_dir / "metadata.json").read_text())
        # PPO.load() may warn about missing env -- harmless for inference
        model = PPO.load(str(version_dir / "model"), print_system_info=False)
        log.info(f"PPO model loaded from {version_dir}")
        return model, metadata

    def promote_champion(self, version_dir: str | Path) -> None:
        """Mark a version directory as the current PPO champion."""
        version_dir = Path(version_dir)
        self._champion_file.write_text(
            json.dumps({"version_dir": str(version_dir)}, indent=2)
        )
        log.info(f"PPO champion promoted: {version_dir.name}")

    def get_champion_dir(self) -> Path | None:
        """Return the champion version directory, or None if no champion set."""
        if not self._champion_file.exists():
            return None
        data = json.loads(self._champion_file.read_text())
        return Path(data["version_dir"])

    def list_versions(self) -> list[dict]:
        """List all saved PPO versions with their metadata, sorted by directory name."""
        versions = []
        for d in sorted(self.registry_dir.iterdir()):
            meta_file = d / "metadata.json"
            if d.is_dir() and meta_file.exists():
                versions.append(json.loads(meta_file.read_text()))
        return versions

    def load_champion(self) -> tuple[PPO, dict]:
        """Load the current PPO champion model.

        Raises:
            RuntimeError: if no champion has been promoted yet (champion.json missing).
            FileNotFoundError: if champion.json points to a directory that no longer exists.
        """
        champ_dir = self.get_champion_dir()
        if champ_dir is None:
            raise RuntimeError(
                "No PPO champion set. Call promote_champion() first."
            )
        return self.load(champ_dir)
