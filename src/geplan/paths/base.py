"""Abstract path protocol and codec utilities.

A ``Path`` is the output of the generative model.  The two concrete
representations — ``WaypointPath`` (coordinate sequence) and
``RasterizedPath`` (grid image) — are defined as PyTree data structures in
``geplan.types``.  This module defines the behavioural protocol plus the
codec that converts between representations.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from geplan.maps.base import Map
from geplan.types import RasterizedPath, WaypointPath


@runtime_checkable
class Path(Protocol):
    """Duck-typed protocol for path representations."""

    def length(self) -> Float[Array, ""]:
        """Total arc length of the path."""
        ...

    def resample(self, n: int) -> WaypointPath:
        """Resample to exactly ``n`` equally-spaced waypoints."""
        ...

    def to_rasterized(self, map_obj: Map) -> RasterizedPath:
        """Render onto a map's grid, returning a ``RasterizedPath``."""
        ...

    def to_waypoints(self) -> WaypointPath:
        """Extract a waypoint-sequence representation."""
        ...


# --------------------------------------------------------------------------- #
#  Path codec                                                                  #
# --------------------------------------------------------------------------- #
def waypoint_to_rasterized(
    path: WaypointPath,
    map_obj: Map,
    thickness: int = 1,
) -> RasterizedPath:
    """Rasterize a waypoint path onto a map grid.

    Pseudocode::

        # For each consecutive pair of waypoints, draw a line on the grid.
        # Use a soft (differentiable) approach for training: place Gaussian
        # bumps at each waypoint and along segments, then normalize.
        #
        # Hard rasterization (for evaluation):
        #   - Convert waypoints to grid coordinates.
        #   - For each segment, use Bresenham's line algorithm (via jax.lax.scan)
        #     to mark grid cells.
        #   - Dilate by ``thickness``.

        grid = jnp.zeros(map_obj.data.grid_shape)
        # ... scan over waypoints, mark cells ...
        return RasterizedPath(grid=grid)
    """
    raise NotImplementedError  # TODO


def rasterized_to_waypoint(
    path: RasterizedPath,
    map_obj: Map,
    n_waypoints: int = 50,
) -> WaypointPath:
    """Extract a waypoint sequence from a rasterized path.

    This operation is NOT differentiable (involves ordering / skeletonization).
    It is only used during post-processing / evaluation.

    Pseudocode::

        # 1. Threshold the probability grid.
        binary = path.grid > 0.5
        # 2. Skeletonize (for 2D: thin to 1px via morphological ops).
        #    For 3D: extract occupied voxels and order them.
        # 3. Find connected components, take the longest.
        # 4. Order cells along the path (endpoints = start/goal region).
        # 5. Resample to ``n_waypoints`` evenly-spaced points.

        # Note: skeletonization is hard to do in pure JAX; consider using
        # scipy.ndimage on the CPU side for post-processing, or implement
        # a simpler "argmax along each row/column" heuristic.
    """
    raise NotImplementedError  # TODO


def resample_waypoints(
    path: WaypointPath,
    n: int,
) -> WaypointPath:
    """Resample a waypoint path to ``n`` equally-arc-spaced points.

    Pseudocode::

        # 1. Compute cumulative arc length along valid segments.
        diffs = jnp.diff(path.waypoints, axis=0)
        seg_lens = jnp.linalg.norm(diffs, axis=-1)
        cumlen = jnp.concatenate([jnp.zeros(1), jnp.cumsum(seg_lens)])
        total = cumlen[-1]

        # 2. Generate n target arc positions: linspace(0, total, n).
        target = jnp.linspace(0, total, n)

        # 3. Interpolate waypoints at those positions.
        #    Use jnp.interp per dimension, or jax.vmap over dims.
        new_waypoints = jax.vmap(lambda t: interpolate(cumlen, path.waypoints, t))(target)
        new_mask = jnp.ones(n, dtype=bool)
        return WaypointPath(waypoints=new_waypoints, valid_mask=new_mask)
    """
    raise NotImplementedError  # TODO


class PathCodec:
    """Higher-level converter between the two path representations.

    Pseudocode — a stateless namespace::

        class PathCodec:
            @staticmethod
            def encode(path: WaypointPath, map_obj: Map) -> RasterizedPath:
                return waypoint_to_rasterized(path, map_obj)

            @staticmethod
            def decode(raster: RasterizedPath, map_obj: Map, n: int = 50) -> WaypointPath:
                return rasterized_to_waypoint(raster, map_obj, n)
    """

    @staticmethod
    def encode(path: WaypointPath, map_obj: Map, **kwargs) -> RasterizedPath:
        return waypoint_to_rasterized(path, map_obj, **kwargs)

    @staticmethod
    def decode(raster: RasterizedPath, map_obj: Map, n: int = 50) -> WaypointPath:
        return rasterized_to_waypoint(raster, map_obj, n_waypoints=n)