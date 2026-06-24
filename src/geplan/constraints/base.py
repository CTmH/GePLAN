"""Abstract constraint protocol and composite constraint.

A ``Constraint`` is any condition the path must satisfy:
  * start/goal matching,
  * obstacle avoidance,
  * path length / smoothness,
  * custom user-defined constraints.

Each constraint exposes three key methods:
  * ``penalty(path, map) -> float``       — differentiable, for training/guidance
  * ``is_satisfied(path, map) -> bool``   — hard check, for evaluation
  * ``gradient(path, map) -> array``       — ∇penalty, for classifier guidance

All are pure functions of ``(path, map)``.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from geplan.maps.base import Map
from geplan.types import WaypointPath


@runtime_checkable
class Constraint(Protocol):
    """Protocol for all path constraints."""

    def penalty(self, path: WaypointPath, map_obj: Map) -> Float[Array, ""]:
        """Differentiable penalty value — lower is better, 0 = no violation."""
        ...

    def is_satisfied(self, path: WaypointPath, map_obj: Map) -> Bool[Array, ""]:
        """Hard constraint check: True if the path fully satisfies this constraint."""
        ...

    def gradient(self, path: WaypointPath, map_obj: Map) -> Float[Array, "..."]:
        """Gradient of penalty w.r.t. ``path.waypoints``.

        Default implementation: ``jax.grad(self.penalty)`` — but constraints
        can provide an analytical gradient for efficiency.
        """
        ...


# --------------------------------------------------------------------------- #
#  Composite constraint                                                         #
# --------------------------------------------------------------------------- #
@runtime_checkable
class CompositeConstraint(Protocol):
    """Weighted combination of multiple constraints.

    Pseudocode::

        class CompositeConstraint:
            def __init__(self, constraints: list[Constraint], weights: list[float]):
                self.constraints = constraints
                self.weights = weights

            def penalty(self, path, map_obj):
                return sum(w * c.penalty(path, map_obj)
                           for c, w in zip(self.constraints, self.weights))

            def is_satisfied(self, path, map_obj):
                return jnp.all(jnp.stack([c.is_satisfied(path, map_obj)
                                          for c in self.constraints]))

            def gradient(self, path, map_obj):
                return sum(w * c.gradient(path, map_obj)
                           for c, w in zip(self.constraints, self.weights))
    """

    constraints: list[Constraint]
    weights: list[float]

    def penalty(self, path: WaypointPath, map_obj: Map) -> Float[Array, ""]:
        raise NotImplementedError  # TODO

    def is_satisfied(self, path: WaypointPath, map_obj: Map) -> Bool[Array, ""]:
        raise NotImplementedError  # TODO

    def gradient(self, path: WaypointPath, map_obj: Map) -> Float[Array, "..."]:
        raise NotImplementedError  # TODO