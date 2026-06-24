"""Collision constraint: path must not pass through obstacles."""

from __future__ import annotations

import flax.struct as struct
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from geplan.maps.base import Map
from geplan.types import WaypointPath
from geplan.constraints.base import Constraint


class CollisionConstraint(struct.PyTreeNode):
    """Penalizes path waypoints that lie inside obstacles.

    The penalty is differentiable: it bilinearly samples the (float) obstacle
    mask at each waypoint's grid coordinates and sums the occupancy values.
    A hard ``is_satisfied`` check thresholds the same quantity.

    Attributes:
        margin        : physical distance buffer added around obstacles.
        sigmoid_sharp : temperature for converting mask to a soft penalty
                        (higher = sharper, less smooth gradients).
    """

    margin: float = 0.0
    sigmoid_sharp: float = 10.0

    def penalty(self, path: WaypointPath, map_obj: Map) -> Float[Array, ""]:
        """Soft collision penalty via interpolated obstacle occupancy.

        Pseudocode::

            # 1. Convert waypoints to grid coordinates.
            grid_pts = map_obj.physical_to_grid(path.waypoints)  # (N, 2)

            # 2. Sample obstacle mask at these points with bilinear interp.
            from jax.scipy.ndimage import map_coordinates
            occ = map_coordinates(
                map_obj.obstacle_mask().astype(jnp.float32),
                grid_pts[..., ::-1].T,  # (row, col) = (y, x)
                order=1, mode='fill', cval=1.0,
            )  # (N,)

            # 3. Soft threshold & sum.
            soft_occ = jax.nn.sigmoid(self.sigmoid_sharp * (occ - 0.5))
            return jnp.sum(soft_occ * path.valid_mask)
        """
        raise NotImplementedError  # TODO

    def is_satisfied(self, path: WaypointPath, map_obj: Map) -> Bool[Array, ""]:
        """True if no waypoint lies inside an obstacle.

        Pseudocode::

            # Hard check: sample mask, threshold at 0.5.
            grid_pts = map_obj.physical_to_grid(path.waypoints)
            occ = map_coordinates(...)  # as above but mode='nearest'
            return jnp.all(occ < 0.5)
        """
        raise NotImplementedError  # TODO

    def gradient(self, path: WaypointPath, map_obj: Map) -> Float[Array, "N D"]:
        """Gradient via autodiff of ``penalty``.

        Pseudocode::

            return jax.grad(lambda p: self.penalty(p, map_obj))(path)
        """
        raise NotImplementedError  # TODO