"""Visualization utilities for evaluation.

Renders generated paths overlaid on their maps for qualitative inspection.
Uses matplotlib for 2D; 3D support via ``mpl_toolkits.mplot3d``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import jax.numpy as jnp
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from geplan.maps.base import Map
from geplan.types import PathData, WaypointPath, RasterizedPath


class Visualizer:
    """Renders paths on maps.

    Pseudocode::

        class Visualizer:
            @staticmethod
            def plot_2d(
                path: WaypointPath,
                map_obj: Map,
                ax=None,
                title: str = "",
            ) -> Figure:
                if ax is None:
                    fig, ax = plt.subplots(figsize=(6, 6))

                # Draw map
                obs = np.array(map_obj.obstacle_mask())
                ax.imshow(obs, cmap='binary', origin='lower')

                # Draw path
                pts = np.array(path.waypoints)
                ax.plot(pts[:, 0], pts[:, 1], 'r-', linewidth=2)
                ax.scatter(pts[0, 0], pts[0, 1], c='green', s=100, zorder=5, label='start')
                ax.scatter(pts[-1, 0], pts[-1, 1], c='blue', s=100, zorder=5, label='goal')

                ax.set_title(title)
                ax.legend()
                return ax.figure

            @staticmethod
            def plot_rasterized(
                path: RasterizedPath,
                map_obj: Map,
                ax=None,
            ) -> Figure:
                # Overlay the path probability grid with a colormap
                ...

            @staticmethod
            def plot_3d(
                path: WaypointPath,
                map_obj: Map,
                ax=None,
            ) -> Figure:
                # 3D scatter + line plot
                ...

            @staticmethod
            def gallery(
                paths: Sequence[PathData],
                maps: Sequence[Map],
                ncols: int = 4,
                output_dir: str | None = None,
            ) -> list[Figure]:
                # Grid of subplots
                ...
    """

    @staticmethod
    def plot_2d(path, map_obj, ax=None, title="") -> Figure:
        raise NotImplementedError  # TODO

    @staticmethod
    def plot_rasterized(path, map_obj, ax=None) -> Figure:
        raise NotImplementedError  # TODO

    @staticmethod
    def plot_3d(path, map_obj, ax=None) -> Figure:
        raise NotImplementedError  # TODO

    @staticmethod
    def gallery(paths, maps, ncols=4, output_dir: str | None = None):
        raise NotImplementedError  # TODO