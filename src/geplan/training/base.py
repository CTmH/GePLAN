"""Abstract trainer protocol and TrainState helpers.

The trainer encapsulates the training loop, optimizer, and checkpointing.
It is itself swappable so that, e.g., a distributed trainer or a custom
multi-GPU trainer can be plugged in without touching model code.
"""

from __future__ import annotations

from typing import Any, Callable, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Float, PRNGKeyArray

from geplan.config import TrainConfig
from geplan.types import Batch, ModelState, TrainState


# --------------------------------------------------------------------------- #
#  TrainState helpers (functional update)                                      #
# --------------------------------------------------------------------------- #
class TrainStateOps:
    """Stateless utility for modifying TrainState in functional style."""

    @staticmethod
    def init(
        model_state: ModelState,
        optimser_config: dict,
    ) -> TrainState:
        """Create an initial ``TrainState``.

        Pseudocode::

            optimizer = build_optimizer(optimser_config)
            opt_state = optimizer.init(model_state.params)
            return TrainState(model=model_state, opt_state=opt_state, step=0)
        """
        raise NotImplementedError  # TODO — optimser_config → optax transformation

    @staticmethod
    def apply_gradients(
        state: TrainState,
        grads: Any,
        optimizer: optax.GradientTransformation,
    ) -> TrainState:
        """Functional gradient application via optax.

        Updates the parameters and optimizer state, increments ``step``.
        Returns a **new** ``TrainState`` — the original is untouched.
        """
        updates, opt_state = optimizer.update(grads, state.opt_state, state.model.params)
        new_params = optax.apply_updates(state.model.params, updates)
        return state.replace(
            model=state.model.replace(params=new_params),
            opt_state=opt_state,
            step=state.step + 1,
        )


# --------------------------------------------------------------------------- #
#  Trainer protocol                                                            #
# --------------------------------------------------------------------------- #
@runtime_checkable
class TrainerProtocol(Protocol):
    """Protocol for training controllers.

    The ``Trainer`` is the orchestrator: it creates the optimizer, runs the
    training loop (calling ``model.loss`` at each step), checkpoints state
    via Orbax, and logs metrics.  All internals are pure functions; only the
    *outer loop* has side effects (logging, checkpoint I/O).
    """

    def create_state(
        self,
        model,
        network,
        key: PRNGKeyArray,
    ) -> TrainState:
        """Initialize optimizer state.

        Pseudocode::

            model_state = model.init(key)
            optimizer = make_optimizer(self.config)
            opt_state = optimizer.init(model_state.params)
            return TrainState(model=model_state, opt_state=opt_state, step=0)
        """
        ...

    def train_step(
        self,
        state: TrainState,
        batch: Batch,
        key: PRNGKeyArray,
    ) -> tuple[TrainState, dict[str, Float[Array, ""]]]:
        """Single gradient step — pure, jit-able.

        Pseudocode::

            grad_fn = jax.value_and_grad(model.loss, has_aux=True)
            (loss, aux), grads = grad_fn(state.model, batch, key)
            state = TrainStateOps.apply_gradients(state, grads, self.optimizer)
            return state, {"loss": loss, **aux}
        """
        ...

    def train_loop(
        self,
        state: TrainState,
        dataset,
        key: PRNGKeyArray,
    ) -> tuple[TrainState, dict[str, list]]:
        """Full training loop — outer Python loop with I/O side effects.

        Pseudocode::

            history = defaultdict(list)
            for step in range(self.config.total_steps):
                batch = next(dataset)
                key, subkey = jax.random.split(key)
                state, metrics = self.train_step(state, batch, subkey)

                if step % self.config.log_every == 0:
                    log(metrics, step)
                if step % self.config.eval_every == 0:
                    eval_metrics = self.eval_fn(state)
                    history[...].append(eval_metrics)
                if step % self.config.save_every == 0:
                    self.ckpt_manager.save(state, step)

            return state, dict(history)
        """
        ...