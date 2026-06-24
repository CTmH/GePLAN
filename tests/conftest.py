"""Shared fixtures and helpers for the GePLAN test suite."""

from __future__ import annotations

import jax
import jax.random as jr
import jax.numpy as jnp
import numpy as np
import pytest

from geplan.types import (
    Batch,
    ConditionData,
    MapData,
    PathData,
    WaypointPath,
    RasterizedPath,
)


# --------------------------------------------------------------------------- #
#  Basic fixtures                                                               #
# --------------------------------------------------------------------------- #
@pytest.fixture
def rng_key():
    """A fixed PRNG key for reproducible tests."""
    return jr.PRNGKey(42)


@pytest.fixture
def map_2d():
    """A simple 16x16 2D occupancy-grid ``MapData``."""
    mask = np.zeros((16, 16), dtype=bool)
    # Place a horizontal wall in the middle with a gap.
    mask[7, :6] = True
    mask[7, 10:] = True
    return MapData(
        obstacle_mask=jnp.array(mask),
        bounds=jnp.array([0.0, 0.0, 1.0, 1.0]),
        resolution=1.0 / 16,
        dim=2,
    )


@pytest.fixture
def waypoint_path():
    """A simple 5-waypoint path on a 2D grid."""
    return WaypointPath(
        waypoints=jnp.array(
            [[0.1, 0.1], [0.3, 0.2], [0.5, 0.5], [0.7, 0.8], [0.9, 0.9]]
        ),
        valid_mask=jnp.ones(5, dtype=bool),
    )


@pytest.fixture
def rasterized_path():
    """A simple 16x16 rasterized path."""
    grid = np.zeros((16, 16), dtype=np.float32)
    grid[2, 2:8] = 1.0
    grid[2:8, 8] = 1.0
    return RasterizedPath(grid=jnp.array(grid))


@pytest.fixture
def condition():
    """Start/goal conditioning for a 2D path."""
    return ConditionData(
        start=jnp.array([0.1, 0.1]),
        goal=jnp.array([0.9, 0.9]),
    )


@pytest.fixture
def batch(map_2d, waypoint_path, condition):
    """A batch with batch size 1 (wrapped via indexing)."""
    return Batch(
        map=map_2d,
        path=PathData(waypoint=waypoint_path, rasterized=None),
        condition=condition,
    )