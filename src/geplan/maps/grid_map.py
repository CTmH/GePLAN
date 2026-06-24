"""Grid-based map implementations (2D and 3D occupancy grids).

The most common map type for path planning: a regular grid where each cell
is either free (0) or occupied (1).

A ``GridMap2D`` wraps a ``MapData`` and provides the spatial bookkeeping
(bounds, resolution, coordinate transforms) plus the ``to_canvas`` method
that turns the grid into a float image for network input.

All methods are pure: they read from ``self.data`` (immutable PyTree) and
return new arrays.  No mutation.
"""

from __future__ import annotations

import flax.struct as struct
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from geplan.types import MapData, WaypointPath, RasterizedPath


# --------------------------------------------------------------------------- #
#  2D                                                                          #
# --------------------------------------------------------------------------- #
class GridMap2D(struct.PyTreeNode):
    """2D occupancy-grid map.

    Attributes:
        data : ``MapData`` with ``obstacle_mask`` of shape ``(H, W)``,
               ``bounds`` ``[x_min, y_min, x_max, y_max]``.
    """

    data: "MapData"

    def obstacle_mask(self) -> Bool[Array, "H W"]:
        return self.data.obstacle_mask

    def bounds(self) -> Float[Array, "4"]:
        return self.data.bounds

    def resolution(self) -> float:
        h = self.data.obstacle_mask.shape[0]
        y_min, y_max = self.data.bounds[1], self.data.bounds[3]
        return (y_max - y_min) / h

    def dim(self) -> int:
        return 2

    def to_canvas(self) -> Float[Array, "C H W"]:
        """Render map as a multi-channel image.

        Channel layout (default — extend via subclass or config):
          0: obstacle mask (float)
          1: distance-to-nearest-obstacle field (precomputed or 0)
        Additional channels (start/goal heatmaps) are added by the data
        pipeline, not the map itself, since they depend on the conditioning.

        Pseudocode::

            obs = self.obstacle_mask().astype(jnp.float32)      # (H, W)
            dist = jax.scipy.ndimage.distance_transform_edt(~obs)  # (H, W)
            dist = dist / dist.max()  # normalize
            return jnp.stack([obs, dist], axis=0)  # (2, H, W)
        """
        raise NotImplementedError  # TODO implement

    def grid_to_physical(self, grid_coords: Float[Array, "... 2"]) -> Float[Array, "... 2"]:
        """Grid indices → physical coordinates.

        Pseudocode::

            res = self.resolution()
            origin = self.data.bounds[:2]  # [x_min, y_min]
            return grid_coords * res + origin
        """
        raise NotImplementedError  # TODO

    def physical_to_grid(self, physical_coords: Float[Array, "... 2"]) -> Float[Array, "... 2"]:
        """Physical coordinates → grid indices (float for interpolation).

        Pseudocode::

            res = self.resolution()
            origin = self.data.bounds[:2]
            return (physical_coords - origin) / res
        """
        raise NotImplementedError  # TODO

    def is_free(self, points: Float[Array, "... 2"]) -> Bool[Array, "..."]:
        """Bilinearly sample the obstacle mask at physical points.

        Pseudocode::

            from jax.scipy.ndimage import map_coordinates
            grid_pts = self.physical_to_grid(points)
            sampled = map_coordinates(
                self.obstacle_mask().astype(jnp.float32),
                grid_pts[..., ::-1].T,  # (2, ...) for (row, col) = (y, x)
                order=1, mode='fill', cval=1.0,
            )
            return sampled < 0.5  # free
        """
        raise NotImplementedError  # TODO


# --------------------------------------------------------------------------- #
#  3D                                                                          #
# --------------------------------------------------------------------------- #
class GridMap3D(struct.PyTreeNode):
    """3D occupancy-grid map.

    Same interface as ``GridMap2D`` but ``obstacle_mask`` has shape
    ``(D, H, W)`` and ``bounds`` is ``[x_min, y_min, z_min, x_max, y_max, z_max]``.
    """

    data: "MapData"

    def obstacle_mask(self) -> Bool[Array, "D H W"]:
        return self.data.obstacle_mask

    def bounds(self) -> Float[Array, "6"]:
        return self.data.bounds

    def resolution(self) -> float:
        raise NotImplementedError  # TODO

    def dim(self) -> int:
        return 3

    def to_canvas(self) -> Float[Array, "C D H W"]:
        raise NotImplementedError  # TODO — analogous to GridMap2D

    def grid_to_physical(self, grid_coords: Float[Array, "... 3"]) -> Float[Array, "... 3"]:
        raise NotImplementedError  # TODO

    def physical_to_grid(self, physical_coords: Float[Array, "... 3"]) -> Float[Array, "... 3"]:
        raise NotImplementedError  # TODO

    def is_free(self, points: Float[Array, "... 3"]) -> Bool[Array, "..."]:
        raise NotImplementedError  # TODO