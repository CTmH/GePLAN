"""U-Net backbone for 2D rasterized path generation, with MFF/MCA injection.

Two conditioning modes (configurable via ``condition_injection``):
  - ``"concat"``:  noise + M_r concatenated at input (1+3=4 channels).
  - ``"mff_mca"``: RRDBMapEncoder + MFF downsampling stages + MCA bottleneck.

Built with Flax in NHWC (channels-last) format.
"""

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float

from geplan.registry import register
from geplan.networks.rrdb import RRDBMapEncoder
from geplan.networks.mff import MFFModule
from geplan.networks.mca import MCAModule


# --------------------------------------------------------------------------- #
#  Time embedding                                                               #
# --------------------------------------------------------------------------- #
class SinusoidalTimeEmbedding(nn.Module):
    """Sinusoidal positional embedding for diffusion/flow timesteps."""

    dim: int = 128

    @nn.compact
    def __call__(self, t: Float[Array, "B"]) -> Float[Array, "B dim"]:
        half = self.dim // 2
        freqs = jnp.exp(-jnp.log(10000.0) * jnp.arange(half, dtype=jnp.float32) / half)
        args = t[:, None] * freqs[None, :]
        emb = jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)
        emb = nn.Dense(self.dim * 4)(emb)
        emb = nn.silu(emb)
        emb = nn.Dense(self.dim * 4)(emb)
        return emb


# --------------------------------------------------------------------------- #
#  Residual block with FiLM time conditioning                                  #
# --------------------------------------------------------------------------- #
class ResBlock(nn.Module):
    """Residual block with FiLM modulation from time embedding."""

    features: int
    time_embed_dim: int = 512
    dropout: float = 0.0

    @nn.compact
    def __call__(self, x, t_emb, train=True):
        C = x.shape[-1]
        h = nn.GroupNorm(8)(x)
        h = nn.silu(h)
        h = nn.Conv(self.features, (3, 3), padding="SAME")(h)

        # FiLM modulation
        scale_shift = nn.Dense(2 * self.features)(nn.silu(t_emb))
        scale, shift = jnp.split(scale_shift, 2, axis=-1)
        scale = scale[:, None, None, :]
        shift = shift[:, None, None, :]
        h = h * (1.0 + scale) + shift

        h = nn.silu(h)
        h = nn.Dropout(self.dropout, deterministic=not train)(h)
        h = nn.Conv(self.features, (3, 3), padding="SAME")(h)

        # Skip connection if channel mismatch
        if C != self.features:
            x = nn.Conv(self.features, (1, 1))(x)
        return x + h


# --------------------------------------------------------------------------- #
#  Self-attention block                                                        #
# --------------------------------------------------------------------------- #
class AttentionBlock(nn.Module):
    """Multi-head self-attention with GroupNorm."""

    channels: int
    num_heads: int = 4
    num_head_channels: int | None = None

    @nn.compact
    def __call__(self, x, train=True):
        B, H, W, C = x.shape
        if self.num_head_channels:
            n_heads = C // self.num_head_channels
        else:
            n_heads = self.num_heads

        gn_groups = min(32, max(C // 2, 1))
        h = nn.GroupNorm(gn_groups)(x)
        h = nn.MultiHeadDotProductAttention(
            num_heads=n_heads,
            qkv_features=C,
            out_features=C,
            use_bias=False,
        )(h.reshape(B, H * W, C), h.reshape(B, H * W, C))
        h = h.reshape(B, H, W, C)
        return x + h


# --------------------------------------------------------------------------- #
#  Down/Up sampling layers                                                     #
# --------------------------------------------------------------------------- #
class Downsample(nn.Module):
    """Strided convolution downsampling."""

    channels: int

    @nn.compact
    def __call__(self, x):
        return nn.Conv(self.channels, (3, 3), strides=(2, 2), padding="SAME")(x)


class Upsample(nn.Module):
    """Nearest-neighbour upsampling followed by convolution."""

    channels: int

    @nn.compact
    def __call__(self, x):
        x = jax.image.resize(x, (x.shape[0], 2 * x.shape[1], 2 * x.shape[2], x.shape[3]),
                             method="nearest")
        return nn.Conv(self.channels, (3, 3), padding="SAME")(x)


# --------------------------------------------------------------------------- #
#  Main UNet2D with MFF/MCA injection support                                  #
# --------------------------------------------------------------------------- #
@register("network", "unet2d")
class UNet2D(nn.Module):
    """2D U-Net for path-region denoising / flow matching.

    Two ``condition_injection`` modes:
      ``"concat"``   — M_r (3 ch) concatenated with the noisy input ``x`` (1 ch)
                      at the very first convolution (total 4 ch).  No RRDB/MFF/MCA.
      ``"mff_mca"``  — M_r fed through a separate ``RRDBMapEncoder``;
                      multi-scale features fused via ``MFFModule`` at each
                      encoder level; ``MCAModule`` at bottleneck.

    Parameters (arch):
      channels                 : per-level channel counts.
      num_res_blocks           : residual blocks per level.
      attention_resolutions    : grid-sizes at which to add self-attention.
      time_embed_dim           : time embedding MLP dimension (dim * 4 internally).
      dropout                  : dropout rate.
      channel_mult             : channel multiplier per level (auto from channels).
      in_channels              : input channels (1 for mff_mca, 4 for concat).
      out_channels             : output channels (1 for single-channel path region).

    Parameters (conditioning):
      condition_injection      : ``"mff_mca"`` or ``"concat"``.
      rrdb_mc                  : RRDB base channel count.
      rrdb_gc                  : RRDB growth channel.
    """

    channels: tuple[int, ...] = (64, 128, 256)
    num_res_blocks: int = 2
    attention_resolutions: tuple[int, ...] = (16, 8)
    time_embed_dim: int = 128
    dropout: float = 0.0
    channel_mult: tuple[int, ...] = (1, 2, 3, 4)
    in_channels: int = 1
    out_channels: int = 1
    condition_injection: str = "mff_mca"
    rrdb_mc: int = 64
    rrdb_gc: int = 32

    def setup(self):
        time_emb_mlp_dim = self.time_embed_dim * 4
        self.time_embed = SinusoidalTimeEmbedding(self.time_embed_dim)

        # ---- Encoder ----
        enc_blocks, enc_attns, enc_downs = [], [], []
        self.enc_first = nn.Conv(self.channels[0], (3, 3), padding="SAME")
        cur_ch = self.channels[0]

        for level, mult in enumerate(self.channel_mult):
            out_ch = self.channels[0] * mult
            level_blocks, level_attns = [], []
            for _ in range(self.num_res_blocks):
                level_blocks.append(ResBlock(out_ch, time_emb_mlp_dim, self.dropout))
                level_attns.append(
                    AttentionBlock(out_ch) if out_ch in self.attention_resolutions else None
                )
            enc_blocks.append(tuple(level_blocks))
            enc_attns.append(tuple(level_attns))
            cur_ch = out_ch
            enc_downs.append(
                Downsample(out_ch) if level < len(self.channel_mult) - 1 else None
            )

        self.enc_blocks = tuple(enc_blocks)
        self.enc_attns = tuple(enc_attns)
        self.enc_downs = tuple(enc_downs)

        # ---- Middle ----
        self.mid_block1 = ResBlock(cur_ch, time_emb_mlp_dim, self.dropout)
        self.mid_attn = AttentionBlock(cur_ch)
        self.mid_block2 = ResBlock(cur_ch, time_emb_mlp_dim, self.dropout)

        # ---- Decoder ----
        dec_blocks, dec_attns, dec_ups = [], [], []
        for level, mult in list(enumerate(self.channel_mult))[::-1]:
            out_ch = self.channels[0] * mult
            level_blocks, level_attns = [], []
            for _ in range(self.num_res_blocks + 1):
                level_blocks.append(ResBlock(out_ch, time_emb_mlp_dim, self.dropout))
                level_attns.append(
                    AttentionBlock(out_ch) if out_ch in self.attention_resolutions else None
                )
            dec_blocks.append(tuple(level_blocks))
            dec_attns.append(tuple(level_attns))
            dec_ups.append(
                Upsample(out_ch) if level < len(self.channel_mult) - 1 else None
            )

        self.dec_blocks = tuple(dec_blocks)
        self.dec_attns = tuple(dec_attns)
        self.dec_ups = tuple(dec_ups)

        # ---- Output ----
        last_ch = self.channels[0]
        self.out_norm = nn.GroupNorm(min(32, max(last_ch // 4, 1)))
        self.out_conv = nn.Conv(self.out_channels, (3, 3), padding="SAME",
                                kernel_init=nn.initializers.zeros)

        # ---- Condition injection ----
        if self.condition_injection == "mff_mca":
            self.rrdb = RRDBMapEncoder(
                in_nc=3, mc=self.rrdb_mc, gc=self.rrdb_gc,
                channel_mult=self.channel_mult,
            )
            self.mff_modules = tuple(
                MFFModule(self.channels[0] * mult)
                for mult in self.channel_mult
            )
            bottleneck_ch = self.channels[0] * self.channel_mult[-1]
            self.mca = MCAModule(channels=bottleneck_ch)
        else:
            self.rrdb = self.mff_modules = self.mca = None

    def __call__(
        self,
        x: Float[Array, "B H W C"],
        *,
        t: Float[Array, "B"] | None = None,
        condition: dict | None = None,
        train: bool = True,
    ) -> Float[Array, "B H W C"]:
        # --- Time embedding ---
        if t is None:
            t = jnp.zeros((x.shape[0],), dtype=jnp.float32)
        t_emb = self.time_embed(t)

        # --- Input conv ---
        h = self.enc_first(x)

        # --- RRDB + MFF injection (if mff_mca mode) ---
        if self.condition_injection == "mff_mca":
            if condition is None:
                raise ValueError("mff_mca mode requires condition with key 'M_r'")
            if isinstance(condition, dict):
                M_r = condition.get("M_r")
            else:
                M_r = getattr(condition, "extra", {}).get("M_r")
            if M_r is None:
                raise ValueError("'M_r' not found in condition")
            map_feats = self.rrdb(M_r)

        # --- Encoder forward ---
        enc_hidden = [h]
        mff_idx = 0

        for level_idx, (res_blocks, attns) in enumerate(zip(self.enc_blocks, self.enc_attns)):
            for res_block, attn in zip(res_blocks, attns):
                h = res_block(h, t_emb, train)
                h = attn(h, train) if attn is not None else h
                enc_hidden.append(h)

            # MFF injection point A: before downsampling
            if self.condition_injection == "mff_mca" and mff_idx < len(self.mff_modules):
                h = self.mff_modules[mff_idx](h, map_feats[mff_idx])
                mff_idx += 1

            # Downsample
            ds = self.enc_downs[level_idx]
            if ds is not None:
                h = ds(h)
                enc_hidden.append(h)

        # MFF injection point B: at bottleneck before middle
        if self.condition_injection == "mff_mca" and mff_idx < len(self.mff_modules):
            h = self.mff_modules[mff_idx](h, map_feats[mff_idx])
            mff_idx += 1

        # --- Middle ---
        h = self.mid_block1(h, t_emb, train)
        h = self.mid_attn(h, train)
        h = self.mid_block2(h, t_emb, train)

        # MCA injection at bottleneck
        if self.condition_injection == "mff_mca":
            h = self.mca(h, map_feats[-1])

        # --- Decoder (reverse levels) ---
        for level_idx, (res_blocks, attns) in enumerate(
            zip(self.dec_blocks, self.dec_attns)
        ):
            up = self.dec_ups[level_idx]
            if up is not None:
                h = up(h)

            for res_block, attn in zip(res_blocks, attns):
                if enc_hidden:
                    h = jnp.concatenate([h, enc_hidden.pop()], axis=-1)
                h = res_block(h, t_emb, train)
                h = attn(h, train) if attn is not None else h

        # --- Output ---
        h = self.out_norm(h)
        h = nn.silu(h)
        return self.out_conv(h)