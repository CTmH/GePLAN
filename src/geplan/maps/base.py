"""Abstract map protocol.

A ``Map`` is the problem environment — the 2D/3D spatial world in which a
path must be generated.  It provides:

  * spatial occupancy (free vs obstacle),
  * coordinate transforms (physical ↔ grid),
  * a ``to_canvas`` method that produces a multi-channel float array
    suitable as network input (the "image" in image-generation framing).

Implementations need not inherit this Protocol — duck typing suffices.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from geplan.types import MapData


@runtime_checkable
class Map(Protocol):
    """Protocol for all map representations."""

    data: MapData

    def obstacle_mask(self) -> Bool[Array, "... H W"] | Bool[Array, "... D H W"]:
        """Boolean occupancy grid: ``True`` = obstacle."""
        ...

    def bounds(self) -> Float[Array, "4"] | Float[Array, "6"]:
        """Physical extents ``[x_min, y_min, (z_min), x_max, y_max, (z_max)]``."""
        ...

    def resolution(self) -> float:
        """Real-world size of one grid cell."""
        ...

    def dim(self) -> int:
        """Spatial dimensionality: 2 or 3."""
        ...

    def to_canvas(self) -> Float[Array, "C H W"] | Float[Array, "C D H W"]:
        """Convert to multi-channel float image for network input.

        Suggested channels (research-extensible):
          0: obstacle mask (0=free, 1=obstacle)
          1: start/goal heatmap (Gaussian centered on each)
          2: distance-to-obstacle field (optional cost signal)
          3+: task-specific channels

        This is the primary "image" that generative models operate on.
        """
        ...

    def grid_to_physical(self, grid_coords: Float[Array, "... D"]) -> Float[Array, "... D"]:
        """Map grid indices → continuous physical coordinates."""
        ...

    def physical_to_grid(self, physical_coords: Float[Array, "... D"]) -> Float[Array, "... D"]:
        """Map physical coordinates → grid indices (float, for interpolation)."""
        ...

    def is_free(self, points: Float[Array, "... D"]) -> Bool[Array, "..."]:
        """Check whether a set of physical points are in free space.

        Implementation hint: use ``jax.scipy.ndimage.map_coordinates`` on
        ``self.obstacle_mask()`` for differentiable interpolation.
        """
        ...