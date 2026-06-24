"""Constraints: conditions the generated path must satisfy.

Each constraint provides:
  * ``penalty``  — a differentiable scalar (for training / guidance)
  * ``is_satisfied`` — a boolean check (for evaluation)
  * ``gradient``   — gradient of penalty w.r.t. path (for classifier guidance)

Constraints are composable: ``CompositeConstraint`` weights multiple
constraints together.
"""

from geplan.constraints.base import Constraint, CompositeConstraint
from geplan.constraints.collision import CollisionConstraint
from geplan.constraints.endpoints import EndpointConstraint
from geplan.constraints.smoothness import SmoothnessConstraint

__all__ = [
    "Constraint",
    "CompositeConstraint",
    "CollisionConstraint",
    "EndpointConstraint",
    "SmoothnessConstraint",
]