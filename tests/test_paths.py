"""Tests for path representations — WaypointPath, RasterizedPath, PathCodec."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from geplan.paths.waypoints import WaypointPathOps
from geplan.types import WaypointPath, RasterizedPath


class TestWaypointPath:
    """Tests for ``WaypointPath`` operations."""

    def test_length_simple(self, waypoint_path):
        """``length`` should equal the sum of segment norms."""
        # Manual computation:
        pts = jnp.array(
            [[0.1, 0.1], [0.3, 0.2], [0.5, 0.5], [0.7, 0.8], [0.9, 0.9]]
        )
        diffs = jnp.diff(pts, axis=0)
        expected = jnp.sum(jnp.linalg.norm(diffs, axis=-1))
        assert jnp.allclose(waypoint_path.length, expected)

    def test_valid_mask(self, waypoint_path):
        """Padding mask should account for unused entries."""
        assert waypoint_path.valid_mask.shape == (5,)
        assert jnp.all(waypoint_path.valid_mask)

    def test_pytree_compatibility(self, waypoint_path):
        """``WaypointPath`` is a valid PyTree."""
        p2 = jax.tree_util.tree_map(lambda x: x * 2.0, waypoint_path)
        assert jnp.allclose(p2.waypoints[0, 0], 0.2)

    def test_smoothness(self, waypoint_path):
        """``WaypointPathOps.smoothness`` — TODO once implemented."""
        # val = WaypointPathOps.smoothness(waypoint_path)
        # assert val.shape == ()
        pytest.skip("smoothness not yet implemented")

    def test_resample(self, waypoint_path):
        """Resample to N waypoints — TODO once implemented."""
        # p10 = WaypointPathOps.resample(waypoint_path, 10)
        # assert p10.waypoints.shape == (10, 2)
        pytest.skip("resample not yet implemented")


class TestRasterizedPath:
    """Tests for ``RasterizedPath`` operations."""

    def test_grid_shape(self, rasterized_path):
        assert rasterized_path.grid.shape == (16, 16)

    def test_cannot_hof(self, rasterized_path):
        """``RasterizedPath`` is a PyTree."""
        p2 = jax.tree_util.tree_map(lambda x: x + 0.5, rasterized_path)
        assert p2.grid[0, 0] == rasterized_path.grid[0, 0] + 0.5