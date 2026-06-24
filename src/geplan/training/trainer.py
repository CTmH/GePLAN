"""Generic training loop with functional progress injection.

The default ``Trainer`` implementation passes ``progress`` (a float in
``[0, 1]`` computed from ``state.step / total_steps``) to the model's
``loss`` method as a keyword argument, enabling CFM weight annealing
without side effects.
"""

from __future__ import annotations

import jax
import optax
from jaxtyping import Array, Float, PRNGKeyArray

from geplan.config import TrainConfig
from geplan.registry import register
from geplan.training.base import TrainStateOps
from geplan.training.checkpoint import CheckpointManager
from geplan.types import Batch, ModelState, TrainState


def make_optimizer(config: TrainConfig) -> optax.GradientTransformation:
    """Build an optax optimizer from training config.

    Composition:
        1. Gradient clipping (optional, by global norm).
        2. AdamW with linear-warmup → cosine-decay LR schedule.
    """
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config.lr,
        warmup_steps=config.warmup_steps,
        decay_steps=config.total_steps,
        end_value=config.lr * 0.01,
    )
    optimizer = optax.adamw(
        learning_rate=schedule,
        weight_decay=config.weight_decay,
    )
    if config.grad_clip is not None and config.grad_clip > 0:
        optimizer = optax.chain(
            optax.clip_by_global_norm(config.grad_clip),
            optimizer,
        )
    return optimizer


@register("trainer", "default")
class Trainer:
    """Default training controller with functional progress injection.

    The trainer is the outer coordinator — it creates the optimizer state,
    runs the training loop, calls the model's ``loss`` with an explicit
    ``progress`` parameter, and delegates checkpointing to Orbax.
    """

    def __init__(self, config: TrainConfig, model=None, ckpt_dir: str = "outputs"):
        self.config = config
        self.model = model
        self.optimizer = make_optimizer(config)
        self.ckpt_manager = CheckpointManager(ckpt_dir)

    # ------------------------------------------------------------------ #
    #  State creation                                                      #
    # ------------------------------------------------------------------ #
    def create_state(
        self, model, network, key: PRNGKeyArray
    ) -> TrainState:
        """Create initial ``TrainState`` from model + optimizer.

        ``network`` is unused here — the model *already* knows its network
        (passed at construction time).  This signature matches the CLI
        convention for component construction.
        """
        model_state = model.init(key)
        opt_state = self.optimizer.init(model_state.params)
        return TrainState(model=model_state, opt_state=opt_state, step=0)

    # ------------------------------------------------------------------ #
    #  Single training step (jittable)                                     #
    # ------------------------------------------------------------------ #
    def train_step(
        self,
        state: TrainState,
        batch: Batch,
        key: PRNGKeyArray,
    ) -> tuple[TrainState, dict[str, Float[Array, ""]]]:
        """Pure-function, jit-able training step.

        Computes ``progress = state.step / total_steps`` and passes it to
        ``self.model.loss(state.model, batch, key, progress=progress)``.
        """
        total = max(self.config.total_steps, 1)
        progress = state.step / total

        (loss_val, aux), grads = jax.value_and_grad(
            self.model.loss, has_aux=True
        )(state.model, batch, key, progress=progress)

        state = TrainStateOps.apply_gradients(state, grads, self.optimizer)
        return state, {"loss": loss_val, **aux}

    # ------------------------------------------------------------------ #
    #  Full training loop (outer loop with I/O side effects)                #
    # ------------------------------------------------------------------ #
    def train_loop(
        self,
        state: TrainState,
        dataset,
        key: PRNGKeyArray,
    ) -> tuple[TrainState, dict]:
        """Full training loop.

        Args:
            state   : initial ``TrainState`` (restore from ckpt or ``create_state``).
            dataset : iterable yielding ``Batch`` PyTrees (must support
                      ``len()`` and ``__getitem__``, or be a generator).
            key     : master PRNG key.

        Returns:
            (final_state, history) where ``history`` is a dict of metric
            name → list of values collected at ``log_every`` intervals.
        """
        history = {}
        for step in range(state.step, self.config.total_steps):
            key, subkey = jax.random.split(key)
            batch = dataset[step % len(dataset)] if hasattr(dataset, "__getitem__") else next(dataset)

            state, metrics = self.train_step(state, batch, subkey)

            if step % self.config.log_every == 0:
                log_str = f"step {step}: " + " | ".join(
                    f"{k}={float(v):.4f}" for k, v in metrics.items()
                )
                print(log_str)
                for k, v in metrics.items():
                    history.setdefault(k, []).append(float(v))

            if step > 0 and step % self.config.save_every == 0:
                self.ckpt_manager.save(state, step)

        return state, history