"""MCA — Map-Conditioned Attention module.

Placed at the U-Net bottleneck (lowest resolution) to fuse deep noise
features with deep map features using parallel spatial and channel attention.
"""

from __future__ import annotations

import flax.linen as nn
import jax.numpy as jnp
from jaxtyping import Array, Float

from geplan.registry import register


@register("network", "mca")
class MCAModule(nn.Module):
    """Map-Conditioned Attention module.

    Two parallel branches:
      - Spatial attention: 4-channel statistics → 1-channel weight map.
      - Channel attention:  4×C global pooled stats → C-channel weight vector.

    Both branches produce learned blend weights ``α`` such that the output is
    an attention-weighted combination of ``x_f`` and ``m_f``.

    Attributes:
        channels : feature channel count at bottleneck.
    """

    channels: int

    @nn.compact
    def __call__(
        self,
        x_f: Float[Array, "B H W C"],
        m_f: Float[Array, "B H W C"],
    ) -> Float[Array, "B H W C"]:
        # ---- Spatial Attention Branch ----
        s_mean_x = jnp.mean(x_f, axis=-1, keepdims=True)
        s_max_x = jnp.max(x_f, axis=-1, keepdims=True)
        s_mean_m = jnp.mean(m_f, axis=-1, keepdims=True)
        s_max_m = jnp.max(m_f, axis=-1, keepdims=True)

        alpha_sa = nn.sigmoid(
            nn.Conv(1, (3, 3), padding="SAME")(
                jnp.concatenate([s_mean_x, s_max_x, s_mean_m, s_max_m], axis=-1)
            )
        )
        f_sa = x_f * alpha_sa + m_f * (1.0 - alpha_sa)

        # ---- Channel Attention Branch ----
        c_avg_x = jnp.mean(x_f, axis=(1, 2), keepdims=True)
        c_max_x = jnp.max(x_f, axis=(1, 2), keepdims=True)
        c_avg_m = jnp.mean(m_f, axis=(1, 2), keepdims=True)
        c_max_m = jnp.max(m_f, axis=(1, 2), keepdims=True)

        cat_ca = jnp.concatenate([c_avg_x, c_max_x, c_avg_m, c_max_m], axis=-1)

        alpha_ca = nn.sigmoid(
            nn.Conv(self.channels, (1, 1))(cat_ca)
        )
        f_ca = x_f * alpha_ca + m_f * (1.0 - alpha_ca)

        # ---- Final fusion ----
        out = nn.Conv(self.channels, (3, 3), padding="SAME")(f_sa + f_ca)
        return out