"""Data transforms / augmentation.

Transforms are pure functions ``Batch -> Batch`` (or individual-component
functions map → map', path → path').  They are composed into a pipeline
that is applied before batching.

Example transforms:
  - map rotation / flip (spatial augmentation)
  - path reversal (start ↔ goal symmetry)
  - path normalization (center / scale)
  - sequence padding (variable → fixed length)
"""

from __future__ import annotations

from typing import Callable, Sequence

import jax
import jax.numpy as jnp
from jaxtyping import Array, PRNGKeyArray

from geplan.registry import register
from geplan.types import Batch


@register("transform", "map_flip")
class MapFlip:
    """Randomly flip map + path horizontally/vertically.

    Pseudocode::

        class MapFlip:
            def __init__(self, prob=0.5):
                self.prob = prob

            def __call__(self, batch, key):
                k1, k2 = jax.random.split(key)
                flip_h = jax.random.bernoulli(k1, self.prob)
                flip_v = jax.random.bernoulli(k2, self.prob)

                # Apply to map
                obs = batch.map.obstacle_mask
                obs = jnp.where(flip_h, jnp.flip(obs, axis=-1), obs)
                obs = jnp.where(flip_v, jnp.flip(obs, axis=-2), obs)

                # Apply to path waypoints
                pts = batch.path.waypoint.waypoints
                pts = pts.at[..., 0].set(jnp.where(flip_h, -pts[..., 0], pts[..., 0]))
                pts = pts.at[..., 1].set(jnp.where(flip_v, -pts[..., 1], pts[..., 1]))

                return batch.replace(
                    map=batch.map.replace(obstacle_mask=obs),
                    ...
                )
    """

    prob: float = 0.5

    def __init__(self, prob: float = 0.5):
        self.prob = prob

    def __call__(self, batch: Batch, key: PRNGKeyArray) -> Batch:
        raise NotImplementedError  # TODO


@register("transform", "path_reverse")
class PathReverse:
    """Reverse the path with probability ``prob`` (start ↔ goal symmetry)."""

    prob: float = 0.5

    def __init__(self, prob: float = 0.5):
        self.prob = prob

    def __call__(self, batch: Batch, key: PRNGKeyArray) -> Batch:
        raise NotImplementedError  # TODO


@register("transform", "normalize")
class NormalizePath:
    """Normalize path coordinates to ``[-1, 1]`` based on map bounds.

    Pseudocode::

        def __call__(self, batch, key=None):
            bounds = batch.map.bounds  # [x_min, y_min, x_max, y_max]
            center = (bounds[:2] + bounds[2:]) / 2
            scale  = (bounds[2:] - bounds[:2]) / 2
            pts = (batch.path.waypoint.waypoints - center) / scale
            return batch.replace(path=batch.path.replace(
                waypoint=batch.path.waypoint.replace(waypoints=pts)))
    """

    def __call__(self, batch: Batch, key: PRNGKeyArray | None = None) -> Batch:
        raise NotImplementedError  # TODO


@register("transform", "pipeline")
class TransformPipeline:
    """Compose multiple transforms in sequence.

    Pseudocode::

        class TransformPipeline:
            def __init__(self, transforms: list[Transform]):
                self.transforms = transforms

            def __call__(self, batch, key):
                for t in self.transforms:
                    key, subkey = jax.random.split(key)
                    batch = t(batch, subkey)
                return batch
    """

    def __init__(self, transforms: Sequence[Callable]):
        self.transforms = list(transforms)

    def __call__(self, batch: Batch, key: PRNGKeyArray) -> Batch:
        raise NotImplementedError  # TODO