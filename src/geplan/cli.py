"""CLI entry points for GePLAN.

Usage::

    geplan train  --config configs/diffusion_grid2d.yaml
    geplan eval   --config configs/diffusion_grid2d.yaml --checkpoint outputs/run/best
    geplan sample --config ... --checkpoint ... --map data/test.npy --output results/

Design note: the CLI is a thin orchestration layer.  All actual logic lives
in the pure-function modules (training, inference, evaluation); the CLI just
glues config → components → pipeline.  This keeps the CLI easy to modify or
replace (e.g. with a notebook or script) without touching core code.
"""

from __future__ import annotations

# import typer  # TODO: add typer to dev extras and implement below

# app = typer.Typer(help="GePLAN: Generative Path Planning CLI")


# @app.command()
def train(config: str, override: list[str] | None = None):
    """Run training.

    Pseudocode::

        cfg = ExperimentConfig.from_yaml(config)
        if override:
            cfg = cfg.merge(parse_overrides(override))
        key = jax.random.PRNGKey(cfg.rng_seed)

        # Build components from registry
        dataset = build("data", cfg.data.type, **cfg.data.params)
        model   = build("model", cfg.model.type, **cfg.model.params)
        network = build("network", cfg.network.type, **cfg.network.params)
        trainer = build("trainer", cfg.training.optimizer, **...)

        # Initialize
        state = trainer.create_state(model, network, key)

        # Train
        history = trainer.train_loop(state, dataset, cfg.training)

        # Save final
        ckpt_manager.save(state, step=cfg.training.total_steps)
    """
    raise NotImplementedError


# @app.command()
def evaluate(config: str, checkpoint: str, output: str | None = None):
    """Run evaluation on a saved checkpoint.

    Pseudocode::
        cfg = ExperimentConfig.from_yaml(config)
        state = ckpt_manager.restore(checkpoint)
        evaluator = build("evaluator", ...)

        dataset = build("data", cfg.data.type, **cfg.data.params)
        sampler = build("sampler", cfg.sampler.type, **cfg.sampler.params)

        paths = []
        for batch in dataset.test_set():
            generated = sampler.sample(state, batch.condition, key)
            paths.append(generated)

        metrics = evaluator.evaluate(paths, dataset.maps, dataset.constraints)
        print(metrics)
        if cfg.evaluation.visualize:
            evaluator.visualize(paths[:cfg.evaluation.num_visualizations], ...)
    """
    raise NotImplementedError


# @app.command()
def sample(
    config: str,
    checkpoint: str,
    map_path: str,
    start: tuple[float, ...] | None = None,
    goal: tuple[float, ...] | None = None,
    output: str = "sampled_paths.npy",
    num_samples: int = 1,
):
    """Generate paths for a single map.

    Pseudocode::
        cfg = ExperimentConfig.from_yaml(config)
        state = ckpt_manager.restore(checkpoint)
        sampler = build("sampler", cfg.sampler.type, **cfg.sampler.params)

        map_data = load_map(map_path)
        condition = ConditionData(start=jnp.array(start), goal=jnp.array(goal))

        key = jax.random.PRNGKey(cfg.rng_seed)
        keys = jax.random.split(key, num_samples)
        paths = jax.vmap(sampler.sample, in_axes=(None, None, 0))(state, condition, keys)

        np.save(output, np.asarray(paths))
    """
    raise NotImplementedError


# def main():
#     app()
#
# if __name__ == "__main__":
#     main()