"""Path representations: the "image" being generated.

Two interchangeable representations:
  * ``WaypointPath``  — ordered coordinate sequence (N, D).
  * ``RasterizedPath``— probability/occupancy grid (H, W) or (D, H, W).

Both implement the ``Path`` protocol and can be converted between each other
via the ``PathCodec`` utilities defined here.
"""

from geplan.paths.base import Path, PathCodec
from geplan.paths.rasterized import RasterizedPathOps
from geplan.paths.waypoints import WaypointPathOps

__all__ = ["Path", "PathCodec", "WaypointPathOps", "RasterizedPathOps"]