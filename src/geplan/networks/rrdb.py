"""RRDB-based map encoder (ported from CFM draft/CFM/improved_diffusion/RRDB.py).

Produce multi-scale map features that are injected into the U-Net via MFF modules.
"""

from __future__ import annotations

import flax.linen as nn
import jax.numpy as jnp
from jaxtyping import Array, Float

from geplan.registry import register


class ResidualDenseBlock_5C(nn.Module):
    """5-layer densely-connected convolution block with SiLU.

    Reference: ESRGAN (RRDB) modified for path-planning maps.

    Attributes:
        nf : number of input / output features.
        gc : growth channel — intermediate channel count.
    """

    nf: int
    gc: int

    @nn.compact
    def __call__(self, x: Float[Array, "B H W C"]) -> Float[Array, "B H W C"]:
        x1 = nn.silu(nn.Conv(self.gc, (3, 3), padding="SAME")(x))
        x2 = nn.silu(nn.Conv(self.gc, (3, 3), padding="SAME")(jnp.concatenate([x, x1], axis=-1)))
        x3 = nn.silu(nn.Conv(self.gc, (3, 3), padding="SAME")(jnp.concatenate([x, x1, x2], axis=-1)))
        x4 = nn.silu(nn.Conv(self.gc, (3, 3), padding="SAME")(jnp.concatenate([x, x1, x2, x3], axis=-1)))
        x5 = nn.Conv(self.nf, (3, 3), padding="SAME")(
            jnp.concatenate([x, x1, x2, x3, x4], axis=-1)
        )
        return x5 + x


class RRDB(nn.Module):
    """Residual-in-Residual Dense Block — 3 stacked RDBs with a main residual.

    Attributes:
        nf : feature count.
        gc : growth channel.
    """

    nf: int
    gc: int

    @nn.compact
    def __call__(self, x: Float[Array, "B H W C"]) -> Float[Array, "B H W C"]:
        out = ResidualDenseBlock_5C(self.nf, self.gc)(x)
        out = ResidualDenseBlock_5C(self.nf, self.gc)(out)
        out = ResidualDenseBlock_5C(self.nf, self.gc)(out)
        return out + x


@register("network", "rrdb_encoder")
class RRDBMapEncoder(nn.Module):
    """Multi-scale map feature extractor using RRDB blocks.

    Produces a list of hierarchical features that align with U-Net's
    encoder resolutions for MFF injection.

    Attributes:
        in_nc         : input channels of M_r (3 for RGB).
        mc            : base channel count.
        gc            : RRDB growth channel.
        channel_mult  : per-level channel multiplier (matching U-Net).
    """

    in_nc: int = 3
    mc: int = 64
    gc: int = 32
    channel_mult: tuple[int, ...] = (1, 2, 3, 4)

    @nn.compact
    def __call__(
        self, m: Float[Array, "B H W C"]
    ) -> list[Float[Array, "B H' W' C'"]]:
        h = nn.Conv(self.mc, (3, 3), padding="SAME")(m)
        features = []
        curr_mc = self.mc

        for i, mult in enumerate(self.channel_mult):
            target_mc = self.mc * mult

            # --- A. Channel alignment ---
            if curr_mc != target_mc:
                h = nn.silu(nn.GroupNorm(1)(nn.Conv(target_mc, (3, 3), padding="SAME")(h)))
            else:
                h = nn.silu(nn.GroupNorm(1)(h))

            # --- B. RRDB feature extraction ---
            h = RRDB(target_mc, self.gc)(h)

            # --- C. Save feature for MFF fusion ---
            features.append(h)

            # --- D. Downsample (except last level) ---
            if i < len(self.channel_mult) - 1:
                h = nn.Conv(target_mc, (3, 3), strides=(2, 2), padding="SAME")(h)
                h = nn.GroupNorm(1)(h)

            curr_mc = target_mc

        # Bottleneck: one extra RRDB at the lowest resolution
        mid = RRDB(curr_mc, self.gc)(h)
        features.append(mid)

        return features