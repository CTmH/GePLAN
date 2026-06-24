"""Abstract network protocol.

All backbones implement the same functional signature so that models
(VAE / Diffusion / Flow Matching) can use any backbone without modification.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import flax.linen as nn
from jaxtyping import Array, Float


@runtime_checkable
class Network(Protocol):
    """Protocol for neural network backbones.

    Every backbone is a ``flax.linen.Module`` with this call signature::

        def __call__(self, x, *, t=None, condition=None, train=True) -> output

    Parameters:
        x         : the noisy sample / latent (shape depends on representation).
        t         : timestep for diffusion/flow models, or ``None`` for VAE.
        condition : map canvas + start/goal conditioning info.
        train     : if ``False``, use running stats for BatchNorm.

    Returns:
        Same shape as ``x`` (for score / vector-field prediction) or the
        decoded path (for VAE decoder).

    The key insight: the *model* decides what ``x`` means (noise to predict,
        latent to decode, velocity to estimate); the *network* just transforms
        inputs to outputs while respecting the conditioning.
    """

    def __call__(
        self,
        x: Float[Array, "..."],
        *,
        t: Float[Array, "..."] | None = None,
        condition: Float[Array, "..."] | None = None,
        train: bool = True,
    ) -> Float[Array, "..."]:
        ...