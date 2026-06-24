"""Endpoint constraint: path must start at ``start`` and end at ``goal``."""

from __future__ import annotations

import flax.struct as struct
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from geplan.maps.base import Map
from geplan.types import ConditionData, WaypointPath
from geplan.constraints.base import Constraint


class EndpointConstraint(struct.PyTreeNode):
    """Enforces that the path's first and last waypoints match start/goal.

    Attributes:
        condition : ``ConditionData`` with ``start`` and ``goal`` arrays.
        tolerance : physical distance below which endpoint is "satisfied".
    """

    condition: ConditionData
    tolerance: float = 0.05

    def penalty(self, path: WaypointPath, map_obj: Map) -> Float[Array, ""]:
        """Sum of squared distances from endpoints to start/goal.

        Pseudocode::

            start_err = path.waypoints[0] - self.condition.start
            goal_err  = path.waypoints[-1] - self.condition.goal
            return jnp.sum(start_err**2) + jnp.sum(goal_err**2)
        """
        raise NotImplementedError  # TODO

    def is_satisfied(self, path: WaypointPath, map_obj: Map) -> Bool[Array, ""]:
        """True if both endpoints are within ``tolerance`` of their targets.

        Pseudocode::

            start_dist = jnp.linalg.norm(path.waypoints[0] - self.condition.start)
            goal_dist  = jnp.linalg.norm(path.waypoints[-1] - self.condition.goal)
            return jnp.logical_and(start_dist < self.tolerance,
                                   goal_dist  < self.tolerance)
        """
        raise NotImplementedError  # TODO

    def gradient(self, path: WaypointPath, map_obj: Map) -> Float[Array, "N D"]:
        """Analytical gradient: 2*(w[0]-start) at index 0, 2*(w[-1]-goal) at -1, 0 elsewhere.

        Pseudocode::

            grad = jnp.zeros_like(path.waypoints)
            grad = grad.at[0].set(2 * (path.waypoints[0] - self.condition.start))
            grad = grad.at[-1].set(2 * (path.waypoints[-1] - self.condition.goal))
            return grad
        """
        raise NotImplementedError  # TODO