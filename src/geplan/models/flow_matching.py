"""Conditional Flow Matching model for path-region generation.

Implements:
  - Optimal-Transport CFM loss with spatially masked flow.
  - Differentiable hard constraint (obstacle velocity pinned to zero).
  - Weight annealing for obstacle regions (progress-dependent).
  - Euler / diffrax ODE sampling with optional post-processing.

Functional API (no side-effects, explicit ``progress`` parameter).
No classifier-free guidance.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, PRNGKeyArray

from geplan.registry import register
from geplan.types import Batch, ConditionData, ModelState, PathData, RasterizedPath


@register("model", "flow_matching")
class FlowMatching:
    """Conditional Flow Matching for rasterized path-region generation.

    Parameters (CFM core):
        sigma_min                  : OT-CFM noise regularisation.
        biased_initialization      : small positive offset added to noise in free space.
        use_spatially_masked_flow  : whether to pin obstacle velocity to zero.
        use_weight_annealing       : whether to linearly ramp obstacle weight.
        weight_obs_initial         : obstacle weight at progress=0.
        weight_obs_target          : obstacle weight at progress=weight_anneal_end.
        weight_anneal_end_progress : progress fraction where weight reaches target.
        num_train_timesteps        : timestep scaling factor (1 if t in [0,1], else 1000).
        condition_injection        : ``"mff_mca"`` or ``"concat"`` — dictates
                                     how M_r enters the network.

    Parameters (injected):
        network : a ``flax.linen.Module`` instance (typically ``UNet2D``).
    """

    sigma_min: float = 1.0e-4
    biased_initialization: float = 0.0
    use_spatially_masked_flow: bool = True
    use_weight_annealing: bool = True
    weight_obs_initial: float = 1.0
    weight_obs_target: float = 50.0
    weight_anneal_end_progress: float = 0.8
    num_train_timesteps: int = 1000
    condition_injection: str = "mff_mca"
    _network = None

    def __init__(
        self,
        sigma_min: float = 1.0e-4,
        biased_initialization: float = 0.0,
        use_spatially_masked_flow: bool = True,
        use_weight_annealing: bool = True,
        weight_obs_initial: float = 1.0,
        weight_obs_target: float = 50.0,
        weight_anneal_end_progress: float = 0.8,
        num_train_timesteps: int = 1000,
        condition_injection: str = "mff_mca",
        network=None,
    ):
        self.sigma_min = sigma_min
        self.biased_initialization = biased_initialization
        self.use_spatially_masked_flow = use_spatially_masked_flow
        self.use_weight_annealing = use_weight_annealing
        self.weight_obs_initial = weight_obs_initial
        self.weight_obs_target = weight_obs_target
        self.weight_anneal_end_progress = weight_anneal_end_progress
        self.num_train_timesteps = num_train_timesteps
        self.condition_injection = condition_injection
        self._network = network

    # ------------------------------------------------------------------ #
    #  Initialisation                                                      #
    # ------------------------------------------------------------------ #
    def init(self, key: PRNGKeyArray, **config) -> ModelState:
        """Initialise network parameters from a dummy forward pass.

        Config (from YAML ``model.params``) can override attributes
        set in ``__init__`` (used when registered via ``registry.build``).

        Pseudocode::

            grid_h, grid_w = config.get("grid_size", (64, 64))
            dummy_x = jnp.ones((1, grid_h, grid_w, in_ch))
            dummy_t = jnp.zeros((1,))
            dummy_cond = ConditionData(
                start=jnp.zeros((2,)),
                goal=jnp.zeros((2,)),
                extra={"M_r": jnp.zeros((1, grid_h, grid_w, 3))},
            )
            params = self._network.init(key, dummy_x, t=dummy_t, condition=dummy_cond)
            return ModelState(params=params)
        """
        grid_size = config.get("grid_size", (64, 64))
        if isinstance(grid_size, int):
            grid_size = (grid_size, grid_size)
        in_ch = 4 if self.condition_injection == "concat" else 1

        dummy_x = jnp.ones((1, *grid_size, in_ch))
        dummy_t = jnp.zeros((1,))
        dummy_cond = ConditionData(
            start=jnp.zeros((2,)),
            goal=jnp.zeros((2,)),
            extra={"M_r": jnp.zeros((1, *grid_size, 3))},
        )
        params = self._network.init(key, dummy_x, t=dummy_t, condition=dummy_cond)
        return ModelState(params=params)

    # ------------------------------------------------------------------ #
    #  Loss function                                                        #
    # ------------------------------------------------------------------ #
    def loss(
        self,
        state: ModelState,
        batch: Batch,
        key: PRNGKeyArray,
        *,
        progress: float = 1.0,
    ) -> tuple[Float[Array, ""], dict]:
        """Conditional Flow Matching loss with spatially masked flow.

        The loss follows the OT-CFM formulation:

            L = E_{t, x_0, x_1} [ ||v_θ(x_t, t) - (x_1 - x_0)||² ]

        with three CFM-specific additions:

          1. **Spatially masked base** — :math:`x_0` is pinned to ``-1``
             inside obstacles (from ``map.obstacle_mask_signed``).
          2. **Spatially masked target field** — :math:`u_t = x_1 - x_0`
             is zeroed in obstacle regions.
          3. **Weight annealing** — obstacle-region squared error is
             weighted by ``w_obs(progress)`` (linear ramp).

        Args:
            state    : model parameters.
            batch    : training batch with ``map.obstacle_mask_signed``,
                       ``condition.extra["M_r"]``, ``path.rasterized.grid``.
            key      : PRNG key.
            progress : training progress in ``[0, 1]`` (from trainer).  Used
                       for weight annealing.

        Returns:
            (loss, aux) where ``aux`` contains ``flow_mse`` (scalar),
            ``mse_obs`` and ``mse_free`` (per-region unweighted MSE).
        """
        k1, k2 = jax.random.split(key)

        # --- Extract data ---
        M_o = batch.map.obstacle_mask_signed  # (B, H, W) in {-1, 1}
        M_r = batch.condition.extra["M_r"]  # (B, H, W, 3)
        target = batch.path.rasterized.grid  # (B, H, W)

        # Add channel dim for 1-channel signals
        M_o = M_o[..., None]  # (B, H, W, 1)
        target = target[..., None]  # (B, H, W, 1)
        B = target.shape[0]

        # --- Sample time & noise ---
        t = jax.random.uniform(k1, (B,), minval=0.0, maxval=1.0)  # (B,)
        noise = jax.random.normal(k2, target.shape)

        # --- x_0 with spatial mask ---
        if self.use_spatially_masked_flow:
            x_0 = jnp.where(
                M_o == -1.0,
                jnp.full_like(noise, -1.0),
                noise + self.biased_initialization,
            )
        else:
            x_0 = noise

        x_1 = target  # (B, H, W, 1)

        # --- OT-CFM interpolation ---
        t_4d = t.reshape((B, 1, 1, 1))
        x_t = (1.0 - t_4d) * x_0 + t_4d * x_1
        u_t = x_1 - x_0  # straight-line velocity field (B, H, W, 1)

        # Clamp target velocity in obstacle regions
        if self.use_spatially_masked_flow:
            u_t = jnp.where(M_o == -1.0, jnp.zeros_like(u_t), u_t)

        # --- Predict velocity via network ---
        t_net = t * self.num_train_timesteps  # scale to expected range
        pred_v = self._network.apply(
            state.params, x_t, t=t_net, condition=batch.condition
        )

        # --- Per-pixel squared error ---
        sq_err = (pred_v - u_t) ** 2  # (B, H, W, 1)

        # --- Weight annealing ---
        if self.use_weight_annealing:
            anneal_frac = min(progress / max(self.weight_anneal_end_progress, 1e-8), 1.0)
            w_obs = self.weight_obs_initial + anneal_frac * (
                self.weight_obs_target - self.weight_obs_initial
            )
        else:
            w_obs = 1.0

        weight_map = jnp.where(
            M_o == -1.0,
            jnp.full_like(sq_err, w_obs),
            jnp.ones_like(sq_err),
        )

        # --- Weighted loss ---
        loss = jnp.mean(weight_map * sq_err)

        # --- Unweighted per-region metrics ---
        mask_obs = (M_o == -1.0).astype(jnp.float32)
        mask_free = (M_o == 1.0).astype(jnp.float32)
        mse_obs = jnp.sum(mask_obs * sq_err) / (jnp.sum(mask_obs) + 1e-8)
        mse_free = jnp.sum(mask_free * sq_err) / (jnp.sum(mask_free) + 1e-8)

        return loss, {"flow_mse": loss, "mse_obs": mse_obs, "mse_free": mse_free}

    # ------------------------------------------------------------------ #
    #  Sampling (raw output, no wrapper)                                   #
    # ------------------------------------------------------------------ #
    def sample(
        self,
        state: ModelState,
        condition: ConditionData,
        key: PRNGKeyArray,
    ) -> Array:
        """Generate a raw CFM sample (single path region).

        .. note::
           This method returns a raw floating-point array ``(1, H, W, 1)``.
           The caller (typically a sampler) is responsible for converting it
           to ``PathData(rasterized=...)`` and applying post-processing
           (``sample_filter``).

        Pseudocode — Euler integration of ``dx/dt = v_θ``::

            M_o = condition.extra["obstacle_mask_signed"]
            M_r = condition.extra["M_r"]
            x = where(M_o == -1, -1.0, noise + biased_init)
            for step i:
                t = (i / num_steps) * num_train_timesteps  # scaled
                v = network(x, t=t, condition=condition)
                x = x + v * dt
            return x
        """
        # The FlowODESampler in inference/samplers.py handles the actual
        # integration loop (Euler or diffrax) and wraps the result.
        raise NotImplementedError(
            "FlowMatching.sample() is a placeholder — use "
            "FlowODESampler.sample() instead."
        )

    # ------------------------------------------------------------------ #
    #  Forward pass network apply                                          #
    # ------------------------------------------------------------------ #
    def apply(
        self,
        state: ModelState,
        x: Array,
        condition: ConditionData,
        key: PRNGKeyArray,
    ) -> Array:
        """Single forward pass of the velocity network.

        Delegates to ``self._network.apply(state.params, x, t=t, condition=condition)``.
        The ``key`` parameter is ignored (used for dropout during training).
        """
        return self._network.apply(state.params, x, condition=condition)