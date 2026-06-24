"""Generative model backbones (VAE, Diffusion, Flow Matching).

Each model implements the ``GenerativeModel`` protocol:
  * ``init``   — create ``ModelState`` from a config + RNG key
  * ``loss``   — compute training loss + auxiliary metrics
  * ``sample`` — generate a path given conditioning + RNG key

All models are registered via ``@register("model", ...)`` so they can be
selected by string in YAML config.
"""

from geplan.models.base import GenerativeModel

# Importing these modules triggers @register decorators at import time.
# They are imported lazily to avoid pulling heavy deps when unused.
# from geplan.models.vae import VAE             # noqa: F401
# from geplan.models.diffusion import Diffusion  # noqa: F401
# from geplan.models.flow_matching import FlowMatching  # noqa: F401

__all__ = ["GenerativeModel"]