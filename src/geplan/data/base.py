"""Abstract dataset protocol.

A ``Dataset`` produces ``Batch`` PyTrees.  The interface follows standard
``__len__`` / ``__getitem__`` plus a ``batched_iterator`` method that
yields batched ``Batch`` objects.

JAX data loading is not as standardized as PyTorch's ``DataLoader``, but
the pattern is:
  1. Index into the dataset to produce individual samples (PyTrees).
  2. ``jax.tree_util.tree_map`` + ``stack`` to batch them.
  3. ``jax.lax.map`` / ``prefetch_to_device`` for pipeline parallelism.
"""

from __future__ import annotations

from typing import Iterator, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jaxtyping import Array, Int, PRNGKeyArray

from geplan.types import Batch


@runtime_checkable
class Dataset(Protocol):
    """Protocol for path-planning datasets."""

    def __len__(self) -> int:
        """Total number of samples."""
        ...

    def __getitem__(self, idx: int) -> Batch:
        """Return a single ``Batch`` (with batch dim = 1 or None).

        Pseudocode::

            map_data = self.maps[idx]
            path_data = self.paths[idx]
            condition = self.conditions[idx]
            return Batch(map=map_data, path=path_data, condition=condition)
        """
        ...

    def batched_iterator(
        self,
        key: PRNGKeyArray,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
    ) -> Iterator[Batch]:
        """Yield batches of ``Batch`` objects.

        Pseudocode::

            indices = jnp.arange(len(self))
            if shuffle:
                indices = jax.random.permutation(key, indices)

            for start in range(0, len(self), batch_size):
                batch_indices = indices[start:start + batch_size]
                if len(batch_indices) < batch_size and drop_last:
                    break
                # Stack individual samples into a batched PyTree.
                samples = [self[i] for i in batch_indices]
                batch = jax.tree_util.tree_map(
                    lambda *xs: jnp.stack(xs), *samples
                )
                yield batch
        """
        ...