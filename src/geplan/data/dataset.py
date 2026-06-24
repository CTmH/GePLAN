"""Concrete dataset implementations.

Two modes:
  1. **Synthetic** (online) — generate maps and ground-truth paths online via
     traditional planners (A*, Dijkstra) and rule-based heuristics.
  2. **From-disk** — load pre-generated (map, path) pairs (placeholder).
"""

from __future__ import annotations

import heapq
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, PRNGKeyArray

from geplan.registry import register
from geplan.data.base import Dataset
from geplan.maps.synthetic import SyntheticMapGenerator
from geplan.types import (
    Batch,
    ConditionData,
    MapData,
    PathData,
    RasterizedPath,
    WaypointPath,
)


# ====================================================================== #
#  Synthetic (online) path-region dataset                                  #
# ====================================================================== #
@register("data", "synthetic_path_region")
class SyntheticPathRegionDataset:
    """Online dataset generating (M_o, M_r, P) triples for CFM training.

    Each call to ``__getitem__``:
      1. Generates a random obstacle map via ``SyntheticMapGenerator``.
      2. Samples start / goal positions in free space.
      3. Solves A* shortest path on the grid.
      4. Dilates the path into a band (the target region ``P``).
      5. Renders ``M_r`` (3-ch RGB map with red start / blue goal markers).

    All processing is done in **numpy** for A* and morphological ops, then
    converted to JAX arrays for the ``Batch`` PyTree.

    Parameters:
        num_samples        : number of distinct samples.
        grid_size          : (H, W) map resolution.
        obstacle_density   : fraction of grid filled with obstacles.
        dilation_radius    : path-band dilation radius (pixels).
        render_markers     : if True, draw red/blue start/goal circles on M_r.
        seed_offset        : RNG offset for reproducible indexing.
    """

    def __init__(
        self,
        num_samples: int = 10000,
        grid_size: tuple[int, int] = (64, 64),
        obstacle_density: float = 0.2,
        dilation_radius: int = 4,
        render_markers: bool = True,
        seed_offset: int = 0,
    ):
        self.num_samples = num_samples
        self.grid_size = grid_size
        self.dilation_radius = dilation_radius
        self.render_markers = render_markers
        self.seed_offset = seed_offset
        self._map_gen = SyntheticMapGenerator(
            grid_size=grid_size, obstacle_density=obstacle_density,
        )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Batch:
        """Generate one (map, M_r, P) triple.

        The RNG is seeded deterministically from ``idx + seed_offset`` so
        that repeated indexing produces the same sample.
        """
        np_rng = np.random.RandomState(idx + self.seed_offset)

        # ---- 1. Generate obstacle map ----
        # SyntheticMapGenerator expects a JAX key; use a deterministic one.
        key = jax.random.PRNGKey(idx + self.seed_offset)
        map_data = self._map_gen.random_rects(key)
        obs_mask = np.asarray(map_data.obstacle_mask)  # (H, W) bool
        H, W = obs_mask.shape

        # ---- 2. Sample start / goal in free space ----
        free_rc = np.argwhere(~obs_mask).astype(np.float32)
        if len(free_rc) < 20:
            # Too little free space — fall back to a simple batch
            return self._fallback(idx)

        chosen = free_rc[np_rng.choice(len(free_rc), size=2, replace=False)]
        start_rc, goal_rc = chosen[0], chosen[1]

        # ---- 3. A* pathfinding ----
        path_rc = _grid_astar(obs_mask, start_rc, goal_rc)
        if path_rc is None or len(path_rc) < 2:
            return self._fallback(idx)

        # ---- 4. Dilate path into region P ----
        from scipy.ndimage import binary_dilation
        path_grid = np.zeros((H, W), dtype=bool)
        for r, c in path_rc.astype(int):
            if 0 <= r < H and 0 <= c < W:
                path_grid[r, c] = True
        dilated = binary_dilation(path_grid, iterations=self.dilation_radius)

        P = dilated.astype(np.float32) * 2.0 - 1.0  # {-1, 1}

        # ---- 5. Render M_r (3-ch RGB) ----
        # Background: obstacle → gray, free → lighter gray
        M_r = np.ones((H, W, 3), dtype=np.float32) * 0.5
        M_r[obs_mask] = 0.0  # obstacles are dark

        if self.render_markers:
            _draw_circle(M_r, start_rc, radius=3, color=np.array([1.0, 0.0, 0.0]))
            _draw_circle(M_r, goal_rc, radius=3, color=np.array([0.0, 0.0, 1.0]))

        M_r = M_r * 2.0 - 1.0  # map to [-1, 1]

        # ---- 6. Assemble Batch ----
        return Batch(
            map=map_data,
            path=PathData(
                waypoint=None,
                rasterized=RasterizedPath(grid=jnp.array(P)),
            ),
            condition=ConditionData(
                start=jnp.array(start_rc[::-1], dtype=jnp.float32) / max(H, W),
                goal=jnp.array(goal_rc[::-1], dtype=jnp.float32) / max(H, W),
                extra={
                    "M_r": jnp.array(M_r, dtype=jnp.float32),
                "obstacle_mask_signed": jnp.array(
                    1.0 - 2.0 * obs_mask.astype(jnp.float32),
                    dtype=jnp.float32,
                ),
                },
            ),
        )

    def _fallback(self, idx: int) -> Batch:
        """Return a trivial batch when A* fails or free space is insufficient."""
        H, W = self.grid_size
        key = jax.random.PRNGKey(idx + self.seed_offset + 99999)
        map_data = self._map_gen.random_rects(key)
        empty_grid = jnp.zeros((H, W), dtype=jnp.float32)
        return Batch(
            map=map_data,
            path=PathData(rasterized=RasterizedPath(grid=empty_grid)),
            condition=ConditionData(
                start=jnp.zeros((2,)),
                goal=jnp.ones((2,)),
                extra={
                    "M_r": jnp.ones((H, W, 3), dtype=jnp.float32),
                    "obstacle_mask_signed": jnp.ones((H, W), dtype=jnp.float32),
                },
            ),
        )


# ====================================================================== #
#  Helpers                                                                 #
# ====================================================================== #
def _grid_astar(
    obstacle_mask: Bool[Array, "H W"],
    start_rc: Float[Array, "2"],
    goal_rc: Float[Array, "2"],
) -> np.ndarray | None:
    """A* shortest path on a 4-connected binary grid.

    Args:
        obstacle_mask : ``(H, W)`` bool array (``True`` = blocked).
        start_rc      : ``(r, c)`` float start indices.
        goal_rc       : ``(r, c)`` float goal indices.

    Returns:
        ``(N, 2)`` numpy float32 array of ``(r, c)`` waypoints, or ``None``
        if no path exists.
    """
    H, W = obstacle_mask.shape
    goal = (int(round(goal_rc[0])), int(round(goal_rc[1])))
    start = (int(round(start_rc[0])), int(round(start_rc[1])))

    if obstacle_mask[start] or obstacle_mask[goal]:
        return None

    open_set: list[tuple[float, tuple[int, int]]] = []
    heapq.heappush(open_set, (0.0, start))
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    g_score: dict[tuple[int, int], float] = {start: 0.0}

    while open_set:
        _, current = heapq.heappop(open_set)
        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            return np.array(path[::-1], dtype=np.float32)

        r, c = current
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and not obstacle_mask[nr, nc]:
                neighbor = (nr, nc)
                tentative = g_score[current] + 1.0
                if neighbor not in g_score or tentative < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative
                    h = np.sqrt((nr - goal[0]) ** 2 + (nc - goal[1]) ** 2)
                    heapq.heappush(open_set, (tentative + h, neighbor))
    return None


def _draw_circle(
    img: np.ndarray,
    center_rc: Float[Array, "2"],
    radius: int,
    color: np.ndarray,
):
    """Draw a filled circle on a 3-channel image (in-place)."""
    r0, c0 = int(round(center_rc[0])), int(round(center_rc[1]))
    H, W = img.shape[:2]
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr * dr + dc * dc <= radius * radius:
                r, c = r0 + dr, c0 + dc
                if 0 <= r < H and 0 <= c < W:
                    img[r, c] = color


# ====================================================================== #
#  From-disk (placeholder)                                                 #
# ====================================================================== #
@register("data", "from_disk")
class FileDataset:
    """Load pre-generated data from disk (placeholder)."""
    def __init__(self, data_dir: str | Path):
        self.data_dir = Path(data_dir)

    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, idx: int) -> Batch:
        raise NotImplementedError