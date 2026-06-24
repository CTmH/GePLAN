"""Synthetic map generation for experiments and testing.

Provides functional generators that produce ``MapData`` PyTrees from a JAX
PRNGKey.  All generators are pure and ``jax.vmap``-able for batch creation.

Example::

    key = jax.random.PRNGKey(42)
    gen = SyntheticMapGenerator(grid_size=64, obstacle_density=0.2)
    maps = jax.vmap(gen.random_rects)(jax.random.split(key, 16))  # (16, ...)
"""

from __future__ import annotations

import flax.struct as struct
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, PRNGKeyArray

from geplan.maps.grid_map import GridMap2D
from geplan.types import MapData


class SyntheticMapGenerator(struct.PyTreeNode):
    """Procedural map generator.

    Parameters:
        grid_size       : (H, W) or int for square grids.
        obstacle_density: fraction of grid to cover with obstacles.
        bounds          : physical extents (auto-computed if not given).
    """

    grid_size: tuple[int, int] = (64, 64)
    obstacle_density: float = 0.2
    bounds: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)

    # ------------------------------------------------------------------ #
    #  Random rectangular obstacles                                      #
    # ------------------------------------------------------------------ #
    def random_rects(self, key: PRNGKeyArray) -> MapData:
        """Place random rectangular obstacles.

        Uses numpy internally for dynamic rectangle placement, then converts
        the result to a JAX PyTree.  This avoids JAX's restriction that slice
        bounds be compile-time constants.

        Returns:
            ``MapData`` with ``obstacle_mask`` of shape ``(H, W)``.
        """
        seed_val = int(jax.random.randint(key, (), 0, 2**31 - 1))
        np_rng = np.random.RandomState(seed_val)
        H, W = self.grid_size

        n_obs = max(1, int(self.obstacle_density * H * W / 20))
        min_size = 3
        max_size = max(H, W) // 4

        grid = np.zeros((H, W), dtype=bool)
        for _ in range(n_obs * 3):  # oversample — some rectangles may be tiny
            if grid.mean() > self.obstacle_density * 1.5:
                break
            y0 = np_rng.randint(0, H - min_size)
            x0 = np_rng.randint(0, W - min_size)
            y1 = np_rng.randint(y0 + min_size, min(y0 + max_size, H) + 1)
            x1 = np_rng.randint(x0 + min_size, min(x0 + max_size, W) + 1)
            grid[y0:y1, x0:x1] = True

        res = float((self.bounds[2] - self.bounds[0]) / max(H, 1))
        return MapData(
            obstacle_mask=jnp.array(grid),
            bounds=jnp.array(self.bounds, dtype=jnp.float32),
            resolution=res,
            dim=2,
        )

    # ------------------------------------------------------------------ #
    #  Recursive maze (binary space partition)                           #
    # ------------------------------------------------------------------ #
    def maze(self, key: PRNGKeyArray, depth: int = 4) -> MapData:
        """Generate a maze via recursive binary-space partitioning.

        Pseudocode::

            # Start with all free, then add walls recursively.
            # This is tricky to express in pure JAX (recursion + variable
            # shapes); options:
            #   a) Pre-allocate a fixed-size mask and update with scan.
            #   b) Generate a fixed-depth BSP tree structure, then
            #      rasterize walls in a vectorized pass.
            mask = jnp.zeros(self.grid_size, dtype=bool)
            # Recurse / scan over partitions, adding wall lines.
            ...
            return MapData(...)
        """
        raise NotImplementedError  # TODO — likely needs jax.lax.scan or loop

    # ------------------------------------------------------------------ #
    #  Random corridors                                                  #
    # ------------------------------------------------------------------ #
    def corridors(self, key: PRNGKeyArray, num_corridors: int = 5, width: int = 3) -> MapData:
        """Place random corridor walls.

        Pseudocode: generate horizontal & vertical line segments as obstacles
        with the given ``width``.  Similar to ``random_rects`` but shapes are
        thin and elongated.
        """
        raise NotImplementedError  # TODO

    # ------------------------------------------------------------------ #
    #  Batch generation via vmap                                          #
    # ------------------------------------------------------------------ #
    def batch_random_rects(self, key: PRNGKeyArray, n: int) -> MapData:
        """Generate ``n`` maps in one call.

        Pseudocode::

            keys = jax.random.split(key, n)
            maps = jax.vmap(self.random_rects)(keys)
            return maps  # MapData with obstacle_mask of shape (n, H, W)
        """
        keys = jax.random.split(key, n)
        return jax.vmap(self.random_rects)(keys)  # pytype: disable=bad-return-type