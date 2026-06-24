"""Denoising Diffusion Probabilistic Model (DDPM) for path generation.

Forward process:  q(x_t | x_0) = sqrt(ᾱ_t) x_0 + sqrt(1 - ᾱ_t) ε
Reverse process:  p_θ(x_{t-1} | x_t) — parameterized by a noise-prediction network

Loss = MSE(ε_pred, ε)  (ε-prediction, or v / x0 with config)

See draft/IMPLEMENTATION_NOTES.md §7.2 for noise schedule choices.
"""

from __future__ import annotations

import flax.struct as struct
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray

from geplan.registry import register
from geplan.types import Batch, ConditionData, ModelState
from geplan.models.base import GenerativeModel


class NoiseSchedule(struct.PyTreeNode):
    """Pre-computed noise schedule (α_t, β_t, ᾱ_t).

    Pseudocode::

        @staticmethod
        def cosine(num_steps, s=0.008):
            # "Improved DDPM" cosine schedule (Nichol & Dhariwal 2021).
            steps = jnp.arange(num_steps + 1)
            f = jnp.cos(((steps / num_steps + s) / (1 + s)) * jnp.pi * 0.5) ** 2
            alpha_bar = f / f[0]
            betas = 1 - alpha_bar[1:] / alpha_bar[:-1]
            betas = jnp.clip(betas, 0, 0.999)
            return NoiseSchedule(betas=betas, alpha_bars=alpha_bar[1:])

        @staticmethod
        def linear(num_steps, beta_start=1e-4, beta_end=0.02):
            betas = jnp.linspace(beta_start, beta_end, num_steps)
            alphas = 1 - betas
            alpha_bars = jnp.cumprod(alphas)
            return NoiseSchedule(betas=betas, alpha_bars=alpha_bars)
    """

    betas: Float[Array, "T"]
    alpha_bars: Float[Array, "T"]

    @property
    def alphas(self) -> Float[Array, "T"]:
        return 1.0 - self.betas

    def forward(
        self,
        x_0: Array,
        noise: Array,
        t: Int[Array, "..."],
    ) -> Array:
        """Forward (q) process: add noise to x_0 at timestep ``t``.

        Pseudocode::

            sqrt_ab = jnp.sqrt(self.alpha_bars[t])          # broadcast
            sqrt_1mab = jnp.sqrt(1 - self.alpha_bars[t])
            return sqrt_ab * x_0 + sqrt_1mab * noise
        """
        raise NotImplementedError  # TODO

    def reverse_step(
        self,
        x_t: Array,
        eps_pred: Array,
        t: Int[Array, "..."],
        key: PRNGKeyArray,
    ) -> Array:
        """One reverse (p_θ) step: x_t → x_{t-1}.

        Pseudocode (DDPM)::
            alpha = self.alphas[t]
            alpha_bar = self.alpha_bars[t]
            mean = (1 / sqrt(alpha)) * (x_t - ((1 - alpha) / sqrt(1 - alpha_bar)) * eps_pred)
            var = self.betas[t]  # fixed variance
            z = noise at t>0 else 0
            return mean + sqrt(var) * z
        """
        raise NotImplementedError  # TODO


@register("model", "diffusion")
class Diffusion:
    """DDPM for path generation.

    Pseudocode::

        class Diffusion:
            def __init__(self, num_steps=1000, schedule="cosine",
                         prediction_type="epsilon", network=None):
                self.num_steps = num_steps
                self.prediction_type = prediction_type
                self.network = network  # flax.linen.Module applied as (x_t, t, condition)
                self.schedule = make_schedule(schedule, num_steps)

            def init(self, key):
                params = self.network.init(key, dummy_x, dummy_t, dummy_cond)
                return ModelState(params=params)

            def loss(self, state, batch, key):
                B = batch.path.shape[0]
                t = jax.random.randint(key, (B,), 0, self.num_steps)
                k1, k2 = jax.random.split(key)
                noise = jax.random.normal(k1, batch.path.shape)
                x_t = self.schedule.forward(batch.path, noise, t)

                pred = self.network.apply(state.params, x_t, t, condition=batch.map)

                if self.prediction_type == "epsilon":
                    target = noise
                elif self.prediction_type == "x0":
                    target = batch.path
                elif self.prediction_type == "v":
                    target = self.schedule.predict_v(batch.path, noise, t)
                else:
                    raise ValueError(...)

                loss = jnp.mean((pred - target) ** 2)
                return loss, {"noise_mse": loss}

            def sample(self, state, condition, key):
                x = jax.random.normal(key, sample_shape)
                keys = jax.random.split(key, self.num_steps)
                for t in reversed(range(self.num_steps)):
                    eps = self.network.apply(state.params, x, t, condition.map)
                    x = self.schedule.reverse_step(x, eps, t, keys[t])
                return x
    """

    num_steps: int = 1000
    prediction_type: str = "epsilon"

    def __init__(self, num_steps=1000, schedule: str = "cosine",
                 prediction_type: str = "epsilon", network=None):
        self.num_steps = num_steps
        self.prediction_type = prediction_type
        self._network = network

    def init(self, key: PRNGKeyArray, **kwargs) -> ModelState:
        raise NotImplementedError  # TODO

    def loss(self, state: ModelState, batch: Batch, key: PRNGKeyArray):
        raise NotImplementedError  # TODO — see pseudocode above

    def sample(self, state: ModelState, condition: ConditionData, key: PRNGKeyArray):
        raise NotImplementedError  # TODO

    def apply(self, state: ModelState, x, condition, key):
        raise NotImplementedError  # TODO