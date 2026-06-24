"""Transformer backbone for waypoint-sequence generation.

Treats each waypoint as a token.  The map is encoded to a sequence of
spatial tokens and used as cross-attention context.  Time conditioning
is injected via an extra learned token or FiLM on the output.

Pseudocode::

    @nn.compact
    def __call__(self, x, *, t=None, condition=None, train=True):
        # x:        (B, N, D)  — path waypoints (tokens).
        # condition:(B, C, H, W) — map canvas.

        # 1. Project waypoints to hidden dimension.
        tokens = nn.Dense(d_model)(x)             # (B, N, d_model)

        # 2. Add positional encoding (learned or sinusoidal).
        tokens = tokens + pos_encoding[:x.shape[1]]

        # 3. Encode map into cross-attention context tokens.
        #    Flatten map to (B, H*W, C), project to d_model.
        map_tokens = condition.reshape((B, -1, condition.shape[1]))
        map_tokens = nn.Dense(d_model)(map_tokens)

        # 4. Time embedding → extra prepended token.
        t_token = SinusoidalTimeEmbedding(d_model)(t)  # (B, d_model)
        tokens = jnp.concatenate([t_token[:, None], tokens], axis=1)

        # 5. Transformer layers.
        for _ in range(n_layers):
            tokens = SelfAttention(d_model, heads=n_heads)(tokens, train)
            tokens = CrossAttention(d_model, heads=n_heads)(tokens, map_tokens)
            tokens = FeedForward(d_model)(tokens)

        # 6. Project back to waypoint dimension.
        return nn.Dense(D)(tokens[:, 1:])  # drop t token, output (B, N, D)
"""

from __future__ import annotations

import flax.linen as nn
from jaxtyping import Array, Float

from geplan.registry import register


@register("network", "transformer")
class Transformer(nn.Module):
    """Transformer backbone for waypoint-sequence path generation.

    Attributes:
        d_model         : hidden dimension of tokens.
        n_heads         : attention heads.
        n_layers        : number of transformer layers.
        d_ff            : feed-forward inner dimension.
        max_waypoints   : max sequence length (for positional encoding buffer).
    """

    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 1024
    max_waypoints: int = 200

    @nn.compact
    def __call__(self, x, *, t=None, condition=None, train=True):
        raise NotImplementedError  # TODO