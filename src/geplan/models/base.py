"""Abstract generative model protocol.

A ``GenerativeModel`` unifies VAE, Diffusion, and Flow Matching under one
interface so that trainers, samplers, and evaluators can operate on any
model without knowing its internal mechanics.

The protocol is deliberately minimal:
  * ``init``    — create initial ``ModelState`` (pure random init).
  * ``loss``    — given state + batch + key, return ``(loss, aux_dict)``.
  * ``sample``  — given state + condition + key, return a generated sample.
  * ``apply``   — forward pass through the underlying network(s).

``aux_dict`` from ``loss`` carries per-step metrics (KL, recon, noise-pred MSE,
etc.) for logging and scheduling.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from geplan.types import Batch, ConditionData, ModelState


@runtime_checkable
class GenerativeModel(Protocol):
    """Protocol for all generative path-planning models."""

    def init(self, key: PRNGKeyArray, **config) -> ModelState:
        """Initialize model parameters from RNG.

        Pseudocode::

            key1, key2 = jax.random.split(key)
            encoder_params = self.encoder.init(key1, dummy_input)
            decoder_params = self.decoder.init(key2, dummy_latent)
            return ModelState(params={...}, batch_stats={...})
        """
        ...

    def loss(
        self,
        state: ModelState,
        batch: Batch,
        key: PRNGKeyArray,
    ) -> tuple[Float[Array, ""], dict]:
        """Compute training loss.

        Returns:
            (loss, aux)  — loss is scalar; aux is a dict of metric name → value.
        """
        ...

    def sample(
        self,
        state: ModelState,
        condition: ConditionData,
        key: PRNGKeyArray,
    ) -> Array:
        """Generate a path sample conditioned on start/goal/map.

        The return type is model-specific:
          * VAE / FlowMatching → decoded path (waypoints or grid).
          * Diffusion         → denoised sample (waypoints or grid).

        The caller (sampler) is responsible for converting this raw output
        into a ``PathData`` via the ``PathCodec``.
        """
        ...

    def apply(
        self,
        state: ModelState,
        x: Array,
        condition: Array,
        key: PRNGKeyArray,
    ) -> Array:
        """Forward pass through the model's network(s).

        For VAE: encode→decode round trip (or just decode for sampling).
        For Diffusion: ``network(x_t, t, condition) → noise/v/x0 prediction``.
        For FlowMatching: ``vector_field(x_t, t, condition) → velocity``.
        """
        ...