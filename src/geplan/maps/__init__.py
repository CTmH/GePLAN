"""Map representations: the "canvas" on which paths are generated."""

from geplan.maps.base import Map, MapData
from geplan.maps.grid_map import GridMap2D, GridMap3D
from geplan.maps.synthetic import SyntheticMapGenerator

__all__ = ["Map", "MapData", "GridMap2D", "GridMap3D", "SyntheticMapGenerator"]