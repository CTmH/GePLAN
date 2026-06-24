"""MLP backbone for waypoint-sequence generation.

Simplest backbone: flatten the path, concatenate with condition, pass
through a stack of MLP layers.  Useful for ablations and understanding
generative model behavior without the spatial structure of a U-Net.
"""

from __future__ import annotations

import flax.linen as nn
import jax.numpy as jnp
from jaxtyping import Array, Float

from geplan.registry import register


@register("network", "mlp")
class MLP(nn.Module):
    """MLP backbone operating on flattened path waypoint sequences.

    Pseudocode::

        @nn.compact
        def __call__(self, x, *, t=None, condition=None, train=True):
            # x:        (B, N, D)  — path waypoints.
            # t:        (B,)       — timestep (or None for VAE).
            # condition:(B, C, H, W) — map canvas (will be flattened).

            h = x.reshape((x.shape[0], -1))   # (B, N*D)

            if condition is not None:
                cond = condition.reshape((condition.shape[0], -1))  # (B, C*H*W)
                h = jnp.concatenate([h, cond], axis=-1)

            if t is not None:
                t_emb = SinusoidalTimeEmbedding(self.time_embed_dim)(t)
                h = jnp.concatenate([h, t_emb], axis=-1)

            for units in self.hidden_dims:
                h = nn.Dense(units)(h)
                h = nn.swish(h)
                if t is not None:
                    h = FiLMModulation()(h, t_emb)

            h = nn.Dense(x.size // x.shape[0])(h)   # match path flat size
            return h.reshape(x.shape)               # restore (B, N, D)
    """

    hidden_dims: tuple[int, ...] = (256, 256, 256)
    time_embed_dim: int = 128

    @nn.compact
    def __call__(self, x, *, t=None, condition=None, train=True):
        raise NotImplementedError  # TODO