"""Operations on ``WaypointPath`` (coordinate-sequence path)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int

from geplan.types import WaypointPath


class WaypointPathOps:
    """Stateless utility methods for ``WaypointPath``.

    All methods are pure functions — no mutation.
    """

    @staticmethod
    def length(path: WaypointPath) -> Float[Array, ""]:
        """Total arc length, respecting ``valid_mask``.

        Implemented as a ``@property`` on ``WaypointPath`` already;
        re-exposed here as a standalone function for use with ``vmap``.
        """
        diffs = jnp.diff(path.waypoints, axis=0)
        seg_lens = jnp.linalg.norm(diffs, axis=-1)
        return jnp.sum(seg_lens * path.valid_mask[:-1])

    @staticmethod
    def resample(path: WaypointPath, n: int) -> WaypointPath:
        """Resample to ``n`` equally-arc-spaced waypoints.

        Pseudocode — see geplan.paths.base.resample_waypoints for full notes.
        """
        raise NotImplementedError  # TODO

    @staticmethod
    def smoothness(path: WaypointPath) -> Float[Array, ""]:
        """Second-order finite-difference norm (curvature proxy).

        Pseudocode::

            pts = path.waypoints
            second_diff = pts[2:] - 2 * pts[1:-1] + pts[:-2]
            return jnp.sum(jnp.linalg.norm(second_diff, axis=-1) * path.valid_mask[2:])
        """
        raise NotImplementedError  # TODO

    @staticmethod
    def pad(paths: list[WaypointPath] | Array, max_len: int) -> WaypointPath:
        """Pad a list of variable-length paths to ``(B, max_len, D)``.

        Pseudocode::

            # Stack with valid masks: False for padding rows.
            batched = ...
            return WaypointPath(waypoints=batched, valid_mask=mask)
        """
        raise NotImplementedError  # TODO

    @staticmethod
    def reverse(path: WaypointPath) -> WaypointPath:
        """Return reversed path (goal → start).

        Pseudocode::

            return path.replace(
                waypoints=path.waypoints[::-1],
                valid_mask=path.valid_mask[::-1],
            )
        """
        raise NotImplementedError  # TODO