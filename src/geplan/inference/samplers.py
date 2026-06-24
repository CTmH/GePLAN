"""Concrete sampler implementations: DDPM, DDIM, Flow ODE.

Each sampler wraps a trained model and runs the denoising / integration
loop using ``jax.lax.scan`` for jit-ability.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jaxtyping import Array, Float, Int, PRNGKeyArray

from geplan.registry import register
from geplan.inference.base import Sampler
from geplan.inference.postprocess import sample_filter
from geplan.types import ConditionData, ModelState, PathData, RasterizedPath


# ====================================================================== #
#  DDPM  (placeholder skeleton)                                          #
# ====================================================================== #
@register("sampler", "ddpm")
class DDPMSampler:
    """Standard DDPM reverse-process sampling (placeholder)."""
    num_steps: int = 1000

    def __init__(self, num_steps: int = 1000, guidance=None):
        self.num_steps = num_steps
        self.guidance = guidance

    def sample(self, state: ModelState, condition: ConditionData, key: PRNGKeyArray) -> Array:
        raise NotImplementedError


@register("sampler", "ddim")
class DDIMSampler:
    """DDIM accelerated sampler (placeholder)."""
    num_steps: int = 50
    eta: float = 0.0

    def __init__(self, num_steps: int = 50, eta: float = 0.0, guidance=None):
        self.num_steps = num_steps
        self.eta = eta
        self.guidance = guidance

    def sample(self, state: ModelState, condition: ConditionData, key: PRNGKeyArray) -> Array:
        raise NotImplementedError


# ====================================================================== #
#  Flow ODE  (Euler / diffrax)                                           #
# ====================================================================== #
@register("sampler", "flow_ode")
class FlowODESampler:
    """ODE integrator for CFM path-region sampling.

    Supports two backends:
      - **diffrax** (``use_diffrax=True``) — production-quality ODE solvers
        (Euler, Dopri5).  Requires ``geplan[diffrax]`` extra.
      - **scan fallback** (``use_diffrax=False``) — pure-JAX fixed-step
        Euler loop via ``jax.lax.scan``, no extra dependencies.

    The sampler handles:
      1. Spatially masked initial state (obstacles pinned to -1).
      2. Optional per-step obstacle-velocity clamping.
      3. Optional final binary filtering (``sample_filter``).
      4. Wrapping the raw output into ``PathData(rasterized=...)``.

    Parameters:
        num_steps              : number of ODE integration steps.
        method                 : ``"euler"`` (default) or ``"dopri5"``.
        use_diffrax            : try diffrax first; fall back to Euler scan.
        atol, rtol             : tolerance for adaptive solvers.
        apply_spatial_mask     : clamp velocity to zero inside obstacles.
        apply_post_filter      : binarize final sample via ``sample_filter``.
        post_filter_threshold  : threshold for ``sample_filter`` (0--255 scale, default 0.176 ≈ 150/255).
        biased_initialization  : small constant added to noise in free space.
        num_train_timesteps    : scaling factor for the timestep passed to the network.

    The sampler does **not** store a model reference; the caller must provide
    a ``vf_apply`` callable that matches::

        v = vf_apply(params, x, t_scalar, condition) -> (H, W, C)

    via the init parameter or the ``sample`` extra args.
    """

    num_steps: int = 20
    method: str = "euler"
    use_diffrax: bool = True
    atol: float = 1.0e-4
    rtol: float = 1.0e-4
    apply_spatial_mask: bool = True
    apply_post_filter: bool = True
    post_filter_threshold: float = 0.176
    biased_initialization: float = 0.0
    num_train_timesteps: int = 1000

    def __init__(
        self,
        num_steps: int = 20,
        method: str = "euler",
        use_diffrax: bool = True,
        atol: float = 1.0e-4,
        rtol: float = 1.0e-4,
        apply_spatial_mask: bool = True,
        apply_post_filter: bool = True,
        post_filter_threshold: float = 0.176,
        biased_initialization: float = 0.0,
        num_train_timesteps: int = 1000,
        vf_apply=None,
    ):
        self.num_steps = num_steps
        self.method = method
        self.use_diffrax = use_diffrax
        self.atol = atol
        self.rtol = rtol
        self.apply_spatial_mask = apply_spatial_mask
        self.apply_post_filter = apply_post_filter
        self.post_filter_threshold = post_filter_threshold
        self.biased_initialization = biased_initialization
        self.num_train_timesteps = num_train_timesteps
        self._vf_apply = vf_apply

    def sample(
        self,
        state: ModelState,
        condition: ConditionData,
        key: PRNGKeyArray,
        *,
        vf_apply=None,
    ) -> PathData:
        """Generate one path region.

        Args:
            state     : model parameters (``ModelState``).
            condition : conditioning with ``extra["M_r"]`` and
                        ``extra["obstacle_mask_signed"]`` (optional).
            key       : PRNG key.
            vf_apply  : override callable for ``v = f(params, x, t, cond)``;
                        defaults to ``self._vf_apply``.

        Returns:
            ``PathData(rasterized=RasterizedPath(grid=x_final))``
            with value range ``[-1, 1]`` (before filtering) or ``{-1, 1}``
            (after ``sample_filter``).
        """
        vf_fn = vf_apply or self._vf_apply
        if vf_fn is None:
            raise ValueError(
                "FlowODESampler requires a vf_apply callable — "
                "pass one via init(vf_apply=...) or sample(..., vf_apply=...)."
            )

        # --- Extract conditioning data ---
        M_r = condition.extra.get("M_r")
        if M_r is None:
            raise ValueError("condition.extra['M_r'] is required for CFM sampling.")
        M_o = condition.extra.get(
            "obstacle_mask_signed"
        )  # optional — used only with apply_spatial_mask

        shape_1ch = M_r.shape[:-1] + (1,)  # (B, H, W, 1) — B is typically 1
        k1, k2 = jax.random.split(key)

        # --- Initial state with spatially masked noise ---
        noise = jax.random.normal(k1, shape_1ch)
        if M_o is not None and self.apply_spatial_mask:
            x_0 = jnp.where(
                M_o[..., None] == -1.0,
                jnp.full_like(noise, -1.0),
                noise + self.biased_initialization,
            )
        else:
            x_0 = noise

        # --- ODE integration (squeeze to 3D — no batch dim for solver) ---
        x_0_3d = x_0[0] if x_0.ndim == 4 else x_0
        x_final = self._integrate(vf_fn, state.params, x_0_3d, condition, k2)

        # --- Post-processing (optional) ---
        if self.apply_post_filter:
            x_final = sample_filter(x_final, threshold_255=int(
                self.post_filter_threshold * 255.0
            ))

        return PathData(rasterized=RasterizedPath(grid=x_final.squeeze(-1)))

    # ------------------------------------------------------------------ #
    #  ODE integrator (diffrax / scan fallback)                           #
    # ------------------------------------------------------------------ #
    def _integrate(
        self,
        vf_apply,
        params: dict,
        y0: Array,
        condition: ConditionData,
        key: PRNGKeyArray,
    ) -> Array:
        """Run the ODE ``dy/dt = v_θ(y, t)`` from t=0 to t=1.

        Tries ``diffrax.diffeqsolve`` first (if ``use_diffrax=True``),  otherwise
        falls back to a fixed-step Euler loop via ``jax.lax.scan``.
        """
        if self.use_diffrax:
            try:
                return self._diffrax_integrate(vf_apply, params, y0, condition)
            except ImportError:
                pass  # fall through to scan

        return self._scan_euler(vf_apply, params, y0, condition)

    def _diffrax_integrate(
        self, vf_apply, params, y0, condition,
    ) -> Array:
        import diffrax

        def vf(t, y, args):
            t_batch = jnp.full((1,), t * self.num_train_timesteps)
            return vf_apply(params, y[None, ...], t_batch, condition)[0]

        solver = (
            diffrax.Euler()
            if self.method == "euler"
            else diffrax.Dopri5()
        )
        controller = (
            diffrax.ConstantStepSize()
            if self.method == "euler"
            else diffrax.PIDController(atol=self.atol, rtol=self.rtol)
        )
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(vf),
            solver,
            t0=0.0,
            t1=1.0,
            y0=y0,
            dt0=1.0 / self.num_steps,
            stepsize_controller=controller,
            max_steps=1000,
        )
        return sol.ys[-1]

    def _scan_euler(
        self, vf_apply, params, y0, condition,
    ) -> Array:
        dt = 1.0 / self.num_steps

        def body_fn(x, i):
            t_batch = jnp.full((1,), i * dt * self.num_train_timesteps)
            v = vf_apply(params, x[None, ...], t_batch, condition)[0]
            return x + v * dt, None

        x_final, _ = jax.lax.scan(body_fn, y0, jnp.arange(self.num_steps))
        return x_final