"""Inference-time post-processing for CFM-generated path regions.

Port of ``script_util.sample_filter`` from the CFM draft.
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float


def sample_filter(
    x: Float[Array, "B C H W"],
    threshold_255: int = 150,
) -> Float[Array, "B C H W"]:
    """Binarize a continuous CFM sample and map back to ``[-1, 1]``.

    Pipeline:
      1. ``x_255 = clamp((x + 1) * 127.5, 0, 255)``
      2. ``x_bin[x_255 > threshold_255] = 255``, else ``0``
      3. ``x_filtered = x_bin / 127.5 - 1``

    Args:
        x: Continuous CFM output in ``[-1, 1]`` (or wider).
        threshold_255: Pixel intensity threshold (0--255).

    Returns:
        Binarized tensor in ``{-1, 1}`` with the same shape.
    """
    x_255 = jnp.clip((x + 1.0) * 127.5, 0.0, 255.0)
    x_bin = jnp.where(x_255 > threshold_255, 255.0, 0.0)
    return x_bin / 127.5 - 1.0