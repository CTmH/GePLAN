"""Guidance strategies for inference-time constraint satisfaction.

Guidance modifies the sampling trajectory (score / velocity field) to bias
generation toward paths satisfying the given constraints.  This is the
primary research lever for applying path-planning constraints within the
generative model framework.

Two main families:
  1. **Classifier-Free Guidance (CFG)** — train with condition dropout,
     inference blends conditional + unconditional scores.
  2. **Constraint / Classifier Guidance** — gradient of a differentiable
     constraint penalty, added to the score.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from geplan.registry import register
from geplan.inference.base import Guidance
from geplan.types import ConditionData


@register("guidance", "classifier_free")
class ClassifierFreeGuidance:
    """Classifier-free guidance: ``(1+w) * cond - w * uncond``.

    Requires the model to have been trained with random condition dropping
    (e.g. 10% drop probability) so that both conditional and unconditional
    predictions are well-formed.

    Attributes:
        weight : guidance scale ``w``.  ``w=0`` → pure conditional,
                 ``w=1`` → balanced blend, higher → more aggressive.

    Pseudocode::

        class ClassifierFreeGuidance:
            def __init__(self, weight=1.0, model=None):
                self.weight = weight
                self.model = model

            def guide(self, x_t, score, t, condition):
                # Run model without conditioning (pass None or zeros)
                uncond_score = self.model.apply(state, x_t, t, None)
                return (1 + self.weight) * score - self.weight * uncond_score
    """

    weight: float = 1.0

    def __init__(self, weight: float = 1.0, model=None):
        self.weight = weight
        self.model = model

    def guide(self, x_t, score, t, condition):
        raise NotImplementedError  # TODO


@register("guidance", "constraint")
class ConstraintGuidance:
    """Gradient-based guidance using a differentiable constraint penalty.

    Modifies the score: ``score' = score - λ(t) * ∇_{x_t} constraint_penalty(x_t)``

    The guidance scale ``λ(t)`` can be time-dependent (e.g., stronger early,
    weaker late) — this is a research design choice.

    Pseudocode::

        class ConstraintGuidance:
            def __init__(self, constraint, scale=1.0, schedule="constant"):
                self.constraint = constraint
                self.scale = scale
                self.schedule = schedule  # "constant", "linear_decay", ...

            def guide(self, x_t, score, t, condition):
                grad = self.constraint.gradient(x_t, condition)
                lam = self._compute_scale(t)
                return score - lam * grad

            def _compute_scale(self, t):
                if self.schedule == "constant":
                    return self.scale
                elif self.schedule == "linear_decay":
                    return self.scale * (1 - t)
                ...
    """

    def __init__(self, constraint=None, scale: float = 1.0, schedule: str = "constant"):
        self.constraint = constraint
        self.scale = scale
        self.schedule = schedule

    def guide(self, x_t, score, t, condition):
        raise NotImplementedError  # TODO


@register("guidance", "composite")
class CompositeGuidance:
    """Blend multiple guidance strategies.

    Pseudocode::

        class CompositeGuidance:
            def __init__(self, guidances: list[Guidance]):
                self.guidances = guidances

            def guide(self, x_t, score, t, condition):
                for g in self.guidances:
                    score = g.guide(x_t, score, t, condition)
                return score
    """

    def __init__(self, guidances=None):
        self.guidances = guidances or []

    def guide(self, x_t, score, t, condition):
        raise NotImplementedError  # TODO