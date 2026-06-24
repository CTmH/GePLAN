"""Neural network backbones (U-Net, MLP, Transformer).

All networks follow a unified Flax interface::

    __call__(x, *, t, condition) -> output

where:
  - ``x``         : the path representation being generated (noisy sample, latent, etc.)
  - ``t``         : diffusion timestep or flow-matching time (``None`` for VAE/MLP)
  - ``condition`` : the map canvas + start/goal conditioning

Conditioning injection strategies are pluggable:
  - FiLM (Feature-wise Linear Modulation) — for U-Net
  - Cross-attention                     — for Transformer
  - Concatenation                       — for MLP
"""

from geplan.networks.base import Network

# from geplan.networks.unet import UNet2D, UNet3D        # noqa: F401
# from geplan.networks.mlp import MLP                    # noqa: F401
# from geplan.networks.transformer import Transformer   # noqa: F401

__all__ = ["Network"]