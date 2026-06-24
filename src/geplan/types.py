"""Core type definitions for GePLAN.

All data structures are immutable PyTrees (via ``flax.struct.PyTreeNode``)
so they compose seamlessly with ``jax.jit``, ``jax.vmap``, ``jax.grad``,
and ``jax.lax.scan``.

Design rules — see draft/FUNCTIONAL_DESIGN.md:
  * No mutable state: use ``.replace()`` to produce updated copies.
  * Shape annotations via ``jaxtyping``.
  * Every type carries all information needed by downstream components.
"""

from __future__ import annotations

import flax.struct as struct
import jax.numpy as jnp
from jaxtyping import Array


class MapData(struct.PyTreeNode):
    """Occupancy-grid map, the "canvas" on which paths are generated.

    Attributes:
        obstacle_mask : bool grid (H, W) or (D, H, W) — True = obstacle.
        bounds        : array [x_min, y_min, (z_min), x_max, y_max, (z_max)].
        resolution    : real-world size of one grid cell.
        dim           : spatial dimensionality (2 or 3).
    """

    obstacle_mask: Array
    bounds: Array
    resolution: float
    dim: int

    @property
    def grid_shape(self):
        return self.obstacle_mask.shape

    @property
    def free_mask(self):
        return jnp.logical_not(self.obstacle_mask)

    @property
    def obstacle_mask_signed(self):
        """CFM 硬约束图: obstacle -> -1, free -> +1.

        ``obstacle_mask`` is ``True`` for obstacle cells.
        This property maps: ``True`` → ``-1``, ``False`` → ``+1``.
        """
        return 1.0 - 2.0 * self.obstacle_mask.astype(jnp.float32)


class WaypointPath(struct.PyTreeNode):
    """Path as an ordered sequence of waypoints.

    Attributes:
        waypoints  : (N, D) float array, D = 2 or 3.
        valid_mask : (N,) bool — False marks padding for variable-length batching.
    """

    waypoints: Array
    valid_mask: Array

    @property
    def length(self):
        diffs = jnp.diff(self.waypoints, axis=0)
        seg_lens = jnp.linalg.norm(diffs, axis=-1)
        return jnp.sum(seg_lens * self.valid_mask[:-1])


class RasterizedPath(struct.PyTreeNode):
    """Path as a probability / occupancy grid.

    Attributes:
        grid : (H, W) or (D, H, W) float array in [0, 1].
    """

    grid: Array


class PathData(struct.PyTreeNode):
    """Unified path container — holds both representations when available."""

    waypoint: object = None
    rasterized: object = None


class ConditionData(struct.PyTreeNode):
    """Conditioning inputs that guide path generation.

    Attributes:
        start : (D,) float — start position.
        goal  : (D,) float — goal position.
        extra : optional dict of extra conditioning arrays.
    """

    start: Array
    goal: Array
    extra: dict = struct.field(default_factory=dict)


class ModelState(struct.PyTreeNode):
    """Model parameters and non-trainable state."""

    params: dict
    batch_stats: dict = struct.field(default_factory=dict)


class TrainState(struct.PyTreeNode):
    """Training state: model state + optimizer state + step counter.

    Optimizer state is kept separately from ModelState so that a single
    ModelState can be shared between train / eval / sample.
    """

    model: ModelState
    opt_state: tuple = ()
    step: int = 0

    def apply_gradients(self, grads, optimizer):
        """Pseudocode — see training/trainer.py for implementation."""
        raise NotImplementedError


class Batch(struct.PyTreeNode):
    """One mini-batch of training/inference data.

    All leaves are batched along axis 0:
        map.obstacle_mask       : (B, H, W)
        path.waypoint.waypoints : (B, N, D)
        condition.start         : (B, D)
    """

    map: MapData
    path: PathData
    condition: ConditionData