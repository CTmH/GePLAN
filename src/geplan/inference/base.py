"""Abstract sampler and guidance protocols.

A ``Sampler`` wraps a trained model to generate paths at inference time.
The key abstraction is:

    sample(model_state, condition, key) -> raw_output

The raw output is then post-processed (e.g., rasterized → waypoints) by
the caller.  Guidance strategies modify the sampling trajectory to
satisfy constraints (classifier-free, constraint-gradient guidance).

Sampling loops use ``jax.lax.scan`` internally so they are fully jit-able.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from geplan.types import ConditionData, ModelState


@runtime_checkable
class Sampler(Protocol):
    """Protocol for path-generating samplers."""

    def sample(
        self,
        state: ModelState,
        condition: ConditionData,
        key: PRNGKeyArray,
    ) -> Array:
        """Generate a single path sample.

        Returns the raw model output (noise-free sample for diffusion,
        decoded path for VAE, integrated state for flow matching).
        """
        ...

    def sample_batch(
        self,
        state: ModelState,
        conditions: ConditionData,
        keys: PRNGKeyArray,
    ) -> Array:
        """Generate a batch of paths — ``vmap`` over ``sample``.

        Default implementation::

            return jax.vmap(self.sample, in_axes=(None, 0, 0))(state, conditions, keys)
        """
        ...


@runtime_checkable
class Guidance(Protocol):
    """Protocol for inference-time guidance strategies.

    Guidance modifies the sampling trajectory to bias generation toward
    constraint-satisfying paths.  This is the key research lever.
    """

    def guide(
        self,
        x_t: Array,             # current sample state
        score: Array,           # model prediction at (x_t, t)
        t: float | int,         # current timestep
        condition: ConditionData,
    ) -> Array:
        """Return a modified score / velocity field incorporating guidance.

        Pseudocode::

            # Classifier-free guidance:
            cond_score   = model(x_t, t, condition)
            uncond_score = model(x_t, t, None)
            return (1 + w) * cond_score - w * uncond_score

            # Constraint guidance:
            grad = jax.grad(constraint_penalty)(x_t)
            return score - guidance_scale * grad
        """
        ...