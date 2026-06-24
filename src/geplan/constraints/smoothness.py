"""Smoothness constraint: path should not have sharp curvature."""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from geplan.maps.base import Map
from geplan.types import WaypointPath
from geplan.constraints.base import Constraint


class SmoothnessConstraint:
    """Penalizes second-order finite differences (curvature proxy).

    ``penalty = Σ ||p_{i+1} - 2 p_i + p_{i-1}||²``

    Higher weight → straighter paths; lower weight → more freedom for the
    generator to produce curved routes.
    """

    weight: float = 1.0

    def __init__(self, weight: float = 1.0):
        self.weight = weight

    def penalty(self, path: WaypointPath, map_obj: Map) -> Float[Array, ""]:
        """Sum of squared second-order differences.

        Pseudocode::

            pts = path.waypoints  # (N, D)
            second_diff = pts[2:] - 2 * pts[1:-1] + pts[:-2]  # (N-2, D)
            sq_norms = jnp.sum(second_diff**2, axis=-1)        # (N-2,)
            return self.weight * jnp.sum(sq_norms * path.valid_mask[1:-1])
        """
        raise NotImplementedError  # TODO

    def is_satisfied(self, path: WaypointPath, map_obj: Map) -> Bool[Array, ""]:
        """Always true — smoothness is a soft preference, not a hard constraint."""
        return jnp.array(True)

    def gradient(self, path: WaypointPath, map_obj: Map) -> Float[Array, "N D"]:
        """Analytical gradient of the second-difference penalty.

        The gradient of ``Σ (p_{i+1} - 2p_i + p_{i-1})²`` w.r.t. ``p_j``
        involves a tridiagonal system.  For simplicity, use autodiff:

        Pseudocode::

            return jax.grad(lambda p: self.penalty(p, map_obj))(path)
        """
        raise NotImplementedError  # TODO