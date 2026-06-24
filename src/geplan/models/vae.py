"""Variational Autoencoder model for path generation.

Architecture:
  * Encoder:  path + map → latent distribution q(z|path, map) → z
  * Decoder:  z + map condition → reconstructed path

Loss = reconstruction_loss + beta * KL(q(z|x) || N(0, 1))

Training: standard ELBO maximization.
Sampling: ``z ~ N(0, 1)`` → decoder → path.
"""

from __future__ import annotations

import flax.struct as struct
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from geplan.registry import register
from geplan.types import Batch, ConditionData, ModelState
from geplan.models.base import GenerativeModel


class VAEConfig:
    latent_dim: int = 64
    beta: float = 1.0          # β-VAE weighting
    reconstruction_type: str = "mse"  # "mse" or "bce" (for rasterized)


@register("model", "vae")
class VAE:
    """β-VAE for path generation.

    The encoder and decoder networks are injected (not hardcoded) so that
    different architectures (MLP for waypoints, U-Net for rasterized) can
    be swapped via config.

    Pseudocode::

        class VAE:
            def __init__(self, latent_dim=64, beta=1.0, encoder=None, decoder=None):
                self.latent_dim = latent_dim
                self.beta = beta
                self.encoder = encoder   # flax.linen.Module
                self.decoder = decoder

            def init(self, key):
                k1, k2 = jax.random.split(key)
                enc_params = self.encoder.init(k1, dummy_input)
                dec_params = self.decoder.init(k2, dummy_latent, dummy_map)
                return ModelState(params={"encoder": enc_params, "decoder": dec_params})

            def loss(self, state, batch, key):
                # --- Encode ---
                mu, logvar = self.encode(state, batch.path, batch.map)
                z = self.reparameterize(mu, logvar, key)

                # --- Decode ---
                recon = self.decode(state, z, batch.map)

                # --- Losses ---
                recon_loss = mse(recon, batch.path)
                kl = -0.5 * jnp.sum(1 + logvar - mu**2 - jnp.exp(logvar), axis=-1)
                loss = recon_loss + self.beta * jnp.mean(kl)

                return loss, {"recon_loss": recon_loss, "kl": jnp.mean(kl)}

            def encode(self, state, path, map):
                feat = self.encoder.apply(state.params["encoder"], path, condition=map)
                mu = feat[..., :self.latent_dim]
                logvar = feat[..., self.latent_dim:]
                return mu, logvar

            def reparameterize(self, mu, logvar, key):
                std = jnp.exp(0.5 * logvar)
                eps = jax.random.normal(key, mu.shape)
                return mu + std * eps

            def decode(self, state, z, map):
                return self.decoder.apply(state.params["decoder"], z, condition=map)

            def sample(self, state, condition, key):
                z = jax.random.normal(key, (self.latent_dim,))
                return self.decode(state, z, condition.map)
    """

    latent_dim: int = 64
    beta: float = 1.0

    def __init__(self, latent_dim: int = 64, beta: float = 1.0,
                 encoder=None, decoder=None):
        self.latent_dim = latent_dim
        self.beta = beta
        self._encoder = encoder
        self._decoder = decoder

    def init(self, key: PRNGKeyArray, **kwargs) -> ModelState:
        raise NotImplementedError  # TODO

    def loss(self, state: ModelState, batch: Batch, key: PRNGKeyArray):
        raise NotImplementedError  # TODO — see pseudocode above

    def sample(self, state: ModelState, condition: ConditionData, key: PRNGKeyArray):
        raise NotImplementedError  # TODO

    def apply(self, state: ModelState, x, condition, key):
        raise NotImplementedError  # TODO