"""Tests for generative models — loss computation, shape, sampling."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest


class TestVAE:
    """Tests for the VAE model (once implemented)."""

    def test_init_shapes(self):
        """``VAE.init`` should return a ``ModelState`` PyTree."""
        # model = VAE(latent_dim=8, encoder=MLP(), decoder=MLP())
        # state = model.init(jax.random.PRNGKey(0))
        # assert isinstance(state, ModelState)
        pytest.skip("VAE not yet implemented")

    def test_loss_scalar(self, batch):
        """``VAE.loss`` should return a scalar loss + aux dict."""
        # model = VAE(...)
        # state = model.init(...)
        # loss, aux = model.loss(state, batch, jax.random.PRNGKey(1))
        # assert loss.shape == ()
        # assert "recon_loss" in aux
        # assert "kl" in aux
        pytest.skip("VAE not yet implemented")

    def test_sample_shape(self):
        """``VAE.sample`` should produce output with the expected shape."""
        pytest.skip("VAE not yet implemented")


class TestDiffusion:
    """Tests for the Diffusion model (once implemented)."""

    def test_noise_schedule_cosine(self):
        """Cosine schedule should have monotonically decreasing ᾱ_t."""
        # sched = NoiseSchedule.cosine(num_steps=100)
        # assert jnp.all(jnp.diff(sched.alpha_bars) < 0)
        pytest.skip("Noise schedule not yet implemented")

    def test_forward_process_preserves_shape(self):
        """q(x_t | x_0) should have the same shape as x_0."""
        # x_0 = jnp.ones((2, 5, 2))
        # eps = jnp.zeros_like(x_0)
        # x_t = sched.forward(x_0, eps, t=0)
        # assert x_t.shape == x_0.shape
        pytest.skip("Diffusion forward process not yet implemented")

    def test_loss_scalar(self, batch):
        """Diffusion loss should be a scalar."""
        # model = Diffusion(num_steps=100, ...)
        # loss, aux = model.loss(state, batch, key)
        # assert loss.shape == ()
        pytest.skip("Diffusion not yet implemented")


class TestFlowMatching:
    """Tests for Flow Matching model (once implemented)."""

    def test_ot_interpolation_endpoints(self):
        """x_t at t=0 ≈ x_0 (base) and x_t at t=1 ≈ x_1 (data)."""
        # x_0 = jnp.ones((2, 5, 2))
        # x_1 = jnp.zeros((2, 5, 2))
        # x_t = (1 - t) * x_0 + t * x_1
        # At t=0: x_t ≈ x_0; at t=1: x_t ≈ x_1
        pytest.skip("Flow matching not yet implemented")

    def test_loss_scalar(self, batch):
        """Flow-matching loss should be a scalar."""
        pytest.skip("Flow matching not yet implemented")