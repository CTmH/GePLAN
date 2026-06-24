"""Loss function registry.

Each generative model type registers its loss function here, but the
primary loss logic lives within the model classes themselves (see
``geplan.models.vae``, ``geplan.models.diffusion``, etc.).

This module provides helper utilities:
  - composing multiple losses (e.g., reconstruction + constraint penalty)
  - loss weighting schedules (e.g., β-VAE annealing)
"""

from __future__ import annotations

from typing import Callable

import jax.numpy as jnp
from jaxtyping import Array, Float

from geplan.registry import register


@register("loss", "composite")
class CompositeLoss:
    """Weighted sum of multiple loss terms.

    Pseudocode::

        class CompositeLoss:
            def __init__(self, losses: list[tuple[float, Callable]]):
                self losses = losses  # [(weight, fn), ...]

            def __call__(self, state, batch, key):
                total = 0.0
                aux = {}
                for weight, fn in self.losses:
                    val, fn_aux = fn(state, batch, key)
                    total = total + weight * val
                    aux.update(fn_aux)
                return total, aux
    """

    def __init__(self, losses: list[tuple[float, Callable]]):
        self.losses = losses

    def __call__(self, state, batch, key):
        raise NotImplementedError  # TODO


@register("loss", "beta_schedule")
class BetaSchedule:
    """Annealing schedule for β-VAE / loss weights.

    Pseudocode::

        class BetaSchedule:
            def __init__(self, start=0.0, end=1.0, warmup_steps=10000):
                self.start = start
                self.end = end
                self.warmup_steps = warmup_steps

            def __call__(self, step):
                frac = min(step / self.warmup_steps, 1.0)
                return self.start + frac * (self.end - self.start)
    """

    def __init__(self, start: float = 0.0, end: float = 1.0, warmup_steps: int = 10000):
        self.start = start
        self.end = end
        self.warmup_steps = warmup_steps

    def __call__(self, step: int) -> float:
        frac = min(step / self.warmup_steps, 1.0)
        return self.start + frac * (self.end - self.start)