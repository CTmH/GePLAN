"""Checkpoint management via Orbax.

Orbax provides a framework-agnostic checkpointing API for JAX/Flax.
This module wraps it for:

  - saving ``TrainState`` at regular intervals,
  - restoring from a directory,
  - tracking "best" checkpoints by a validation metric.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import orbax.checkpoint as ocp  # TODO: verify API version compatibility
import jax
from jaxtyping import PRNGKeyArray

from geplan.types import TrainState


class CheckpointManager:
    """Wraps Orbax for GePLAN-style checkpoints.

    Pseudocode::

        class CheckpointManager:
            def __init__(self, root_dir: str, max_to_keep: int = 5):
                self.root = Path(root_dir)
                self.max_to_keep = max_to_keep
                self.pytree_options = ocp.PyTreeSaveOptions()

            def save(self, state: TrainState, step: int, force: bool = False):
                # Orbax saves the TrainState PyTree.
                ckpt_dir = self.root / f"step_{step}"
                ocp.save_pytree(state, ckpt_dir, force=force)
                self._prune_old()

            def restore(self, path: str | Path) -> TrainState:
                return ocp.restore_pytree(path)

            def restore_latest(self) -> TrainState | None:
                steps = sorted(self._list_steps())
                return self.restore(steps[-1]) if steps else None

            def restore_best(self, metric: str = "val_loss") -> TrainState | None:
                # Load history.json, find step with lowest val_loss, restore.
                ...

            def _prune_old(self):
                # Keep only the latest ``max_to_keep`` checkpoints.
                ...
    """

    def __init__(self, root_dir: str | Path, max_to_keep: int = 5):
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_to_keep = max_to_keep

    def save(self, state: TrainState, step: int, force: bool = False) -> None:
        """Save ``TrainState`` under ``root/step_{step}``."""
        raise NotImplementedError  # TODO

    def restore(self, path: str | Path) -> TrainState:
        """Restore a ``TrainState`` from a checkpoint directory."""
        raise NotImplementedError  # TODO

    def restore_latest(self) -> TrainState | None:
        """Restore the most recent checkpoint, or ``None`` if none exist."""
        raise NotImplementedError  # TODO

    def restore_best(self, metric: str = "val_loss") -> TrainState | None:
        """Restore the best checkpoint by the given metric."""
        raise NotImplementedError  # TODO

    def _list_steps(self) -> list[int]:
        """Return sorted list of checkpointed step numbers."""
        raise NotImplementedError  # TODO