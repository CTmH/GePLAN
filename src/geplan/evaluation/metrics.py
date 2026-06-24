"""Path quality metrics.

Metrics assess:
  - **validity**: success_rate, collision_free_rate
  - **optimality**: path_length_ratio (vs A*/RRT ground truth)
  - **quality**: smoothness, curvature
  - **diversity**: pairwise distance among multi-samples
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from geplan.registry import register
from geplan.maps.base import Map
from geplan.constraints.base import Constraint
from geplan.types import WaypointPath, PathData


@register("metric", "success_rate")
class SuccessRate:
    """Fraction of paths satisfying ALL hard constraints.

    Pseudocode::

        def __call__(self, paths, maps, constraints):
            results = []
            for path, map_obj in zip(paths, maps):
                satisfied = jnp.all(jnp.stack(
                    [c.is_satisfied(path, map_obj) for c in constraints]
                ))
                results.append(satisfied)
            return jnp.mean(jnp.stack(results))
    """

    def __call__(self, paths, maps, constraints):
        raise NotImplementedError  # TODO


@register("metric", "collision_free")
class CollisionFreeRate:
    """Fraction of paths with no obstacle collision."""

    def __call__(self, paths, maps, constraints):
        raise NotImplementedError  # TODO


@register("metric", "length_ratio")
class LengthRatio:
    """Generated path length / optimal (ground-truth) path length.

    A ratio close to 1.0 indicates near-optimal paths.

    Pseudocode::

        def __call__(self, paths, gt_paths, maps):
            ratios = []
            for path, gt in zip(paths, gt_paths):
                gen_len  = path.waypoint.length
                opt_len  = gt.waypoint.length
                ratios.append(gen_len / opt_len)
            return jnp.mean(jnp.stack(ratios))
    """

    def __call__(self, paths, gt_paths, maps):
        raise NotImplementedError  # TODO


@register("metric", "smoothness")
class Smoothness:
    """Mean second-order finite-difference norm (lower = smoother).

    Pseudocode::

        def __call__(self, paths, maps):
            vals = []
            for path in paths:
                pts = path.waypoint.waypoints
                second = pts[2:] - 2 * pts[1:-1] + pts[:-2]
                vals.append(jnp.mean(jnp.linalg.norm(second, axis=-1)))
            return jnp.mean(jnp.stack(vals))
    """

    def __call__(self, paths, maps):
        raise NotImplementedError  # TODO


@register("metric", "diversity")
class Diversity:
    """Mean pairwise distance among multiple sampled paths.

    Pseudocode::

        def __call__(self, paths_batch):
            # paths_batch: list of paths generated for the SAME condition.
            B = len(paths_batch)
            total = 0
            count = 0
            for i in range(B):
                for j in range(i+1, B):
                    d = chamfer_distance(paths_batch[i], paths_batch[j])
                    total += d; count += 1
            return total / count
    """

    def __call__(self, paths_batch):
        raise NotImplementedError  # TODO


@register("metric", "f1_score")
class F1Score:
    """Pixel-level F1 between generated and ground-truth path regions.

    Both tensors are threshold-binarized at ``level`` before computing
    precision / recall / F1.

    Pseudocode::

        target_bin = target > 0.
        pred_bin   = pred > level
        tp = (pred_bin & target_bin).sum(axis=(1,2,3))
        fp = (pred_bin & ~target_bin).sum(axis=(1,2,3))
        fn = (~pred_bin & target_bin).sum(axis=(1,2,3))
        precision = tp / (tp + fp + 1e-8)
        recall    = tp / (tp + fn + 1e-8)
        f1 = 2 * p * r / (p + r + 1e-8)
        return f1.mean()
    """

    level: float = 0.0

    def __init__(self, level: float = 0.0):
        self.level = level

    def __call__(self, pred, target, **kwargs):
        raise NotImplementedError  # TODO


@register("metric", "collision_rate")
class CollisionRate:
    """Fraction of generated path-region pixels overlapping obstacles.

    Pseudocode::

        # pred and obstacle_mask should be binarisable.
        pred_bin  = pred > 0.
        obs_bin   = obstacle_mask  # bool, True = obstacle
        overlap   = (pred_bin & obs_bin).sum(axis=(1,2,3))
        total     = pred_bin.sum(axis=(1,2,3)) + 1e-8
        return (overlap / total).mean()
    """

    def __call__(self, pred, obstacle_mask, **kwargs):
        raise NotImplementedError  # TODO