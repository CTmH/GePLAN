"""GePLAN: Generative Path Planning with image generation models on JAX.

This library treats path planning as an image generation problem: maps are
canvases, obstacles are masked regions, and paths are the generated images.
Generative backbones (VAE, Diffusion, Flow Matching) are swappable via a
component registry, configured entirely through YAML files.

All modules follow JAX's functional programming paradigm: state is explicit
and immutable (PyTrees), training/inference are pure functions, and every
pipeline component is independently replaceable.
"""

from geplan.types import (
    Batch,
    ConditionData,
    MapData,
    ModelState,
    PathData,
    TrainState,
)
from geplan.registry import build, register

__version__ = "0.1.0"

__all__ = [
    "Batch",
    "ConditionData",
    "MapData",
    "ModelState",
    "PathData",
    "TrainState",
    "build",
    "register",
]