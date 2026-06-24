"""MFF — Multi-scale Feature Fusion module.

Injected at each level of the U-Net encoder (just before downsampling) to
fuse the current noise feature with the map encoder's hierarchical features.
"""

from __future__ import annotations

import flax.linen as nn
import jax.numpy as jnp
from jaxtyping import Array, Float

from geplan.registry import register


@register("network", "mff")
class MFFModule(nn.Module):
    """Multi-scale Feature Fusion module.

    Takes U-Net noise feature ``x_f`` and map feature ``m_f`` at the same
    spatial resolution, fuses them via channel compression + spatial conv.

    Attributes:
        channels : output channel count (matches U-Net level).
    """

    channels: int

    @nn.compact
    def __call__(
        self,
        x_f: Float[Array, "B H W C"],
        m_f: Float[Array, "B H W C"],
    ) -> Float[Array, "B H W C"]:
        combined = jnp.concatenate([x_f, m_f], axis=-1)

        h = nn.Conv(self.channels, (1, 1))(combined)
        h = nn.silu(nn.GroupNorm(1)(h))

        h = nn.Conv(self.channels, (3, 3), padding="SAME")(h)
        h = nn.silu(nn.GroupNorm(1)(h))

        return h