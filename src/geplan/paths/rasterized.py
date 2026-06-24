"""Operations on ``RasterizedPath`` (grid-image path)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from geplan.types import RasterizedPath


class RasterizedPathOps:
    """Stateless utility methods for ``RasterizedPath``.

    All methods are pure functions.
    """

    @staticmethod
    def threshold(path: RasterizedPath, level: float = 0.5) -> Bool[Array, "..."]:
        """Binarize the probability grid.

        Pseudocode::

            return path.grid > level
        """
        raise NotImplementedError  # TODO

    @staticmethod
    def collision_rate(
        path: RasterizedPath,
        obstacle_mask: Bool[Array, "..."],
    ) -> Float[Array, ""]:
        """Fraction of path voxels that overlap obstacles.

        Pseudocode::

            path_mask = path.grid > 0.5
            overlap = jnp.logical_and(path_mask, obstacle_mask)
            return jnp.sum(overlap) / jnp.maximum(jnp.sum(path_mask), 1)
        """
        raise NotImplementedError  # TODO

    @staticmethod
    def dilate(path: RasterizedPath, iterations: int = 1) -> RasterizedPath:
        """Morphologically dilate the path (thicken).

        Pseudocode::

            # Use max-pool with kernel size 3 as a differentiable dilation.
            from jax.scipy.ndimage import maximum_filter
            grid = maximum_filter(path.grid, size=3, mode='constant', cval=0.0)
            # iterate ``iterations`` times
            return path.replace(grid=grid)
        """
        raise NotImplementedError  # TODO

    @staticmethod
    def connectivity_score(path: RasterizedPath) -> Float[Array, ""]:
        """Heuristic connectivity: fraction of 4-neighbors that are occupied.

        High score → path is a connected "stroke" rather than scattered blobs.

        Pseudocode::

            # Count adjacent occupied pixels via shifted-and comparisons.
            mask = path.grid > 0.5
            ...
        """
        raise NotImplementedError  # TODO