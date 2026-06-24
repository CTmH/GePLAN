"""Tests for map representations — shapes, coordinates, PyTree compatibility."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from geplan.maps.grid_map import GridMap2D
from geplan.maps.synthetic import SyntheticMapGenerator


class TestGridMap2D:
    """Tests for the 2D grid-map implementation (once implemented)."""

    def test_map_shapes(self, map_2d):
        """``MapData`` carries arrays of the expected shapes."""
        assert map_2d.obstacle_mask.shape == (16, 16)
        assert map_2d.bounds.shape == (4,)
        assert map_2d.dim == 2

    def test_free_mask(self, map_2d):
        """``free_mask`` is the logical complement of ``obstacle_mask``."""
        assert jnp.all(map_2d.free_mask == ~map_2d.obstacle_mask)

    def test_pytree_compatibility(self, map_2d):
        """``MapData`` is a PyTree — ``tree_map`` works on it."""
        m2 = jax.tree_util.tree_map(lambda x: x + 1.0, map_2d)
        assert m2 is not map_2d
        # bounds should be modified; dim (python int) is static and should not.
        assert m2.bounds[0] == map_2d.bounds[0] + 1.0

    def test_grid_to_physical(self, map_2d):
        """TODO: once ``GridMap2D.grid_to_physical`` is implemented, verify."""
        # gmap = GridMap2D(data=map_2d)
        # physical = gmap.grid_to_physical(jnp.array([8.0, 8.0]))
        # expected = midpoint of bounds
        pytest.skip("GridMap2D not yet implemented")


class TestSyntheticMapGenerator:
    """Tests for the synthetic-map generator."""

    def test_random_rects_shape(self):
        """A generated map has the expected shape."""
        gen = SyntheticMapGenerator(grid_size=(32, 32), obstacle_density=0.1)
        # TODO: once implemented:
        # m = gen.random_rects(jax.random.PRNGKey(0))
        # assert m.obstacle_mask.shape == (32, 32)
        pytest.skip("SyntheticMapGenerator not yet implemented")

    def test_batch_vmap(self):
        """``batch_random_rects`` should produce stacked maps."""
        gen = SyntheticMapGenerator(grid_size=(32, 32))
        # maps = gen.batch_random_rects(jax.random.PRNGKey(0), 4)
        # assert maps.obstacle_mask.shape == (4, 32, 32)
        pytest.skip("SyntheticMapGenerator not yet implemented")