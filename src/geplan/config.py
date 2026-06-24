"""Experiment configuration: YAML -> typed dataclass.

Every experiment is defined by a single YAML file with nested sections:
``data``, ``model``, ``network``, ``training``, ``sampler``, ``evaluation``.
Each section maps to a dataclass so the entire config is statically typed
and IDE-completable.

Example YAML structure — see configs/default.yaml for the full template.

    rng_seed: 42
    data:
      type: synthetic
      params: { ... }
    model:
      type: diffusion
      params: { ... }
    ...
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ComponentConfig:
    """Generic ``{type: str, params: dict}`` block — used for every
    registry-resolved component (data, model, network, sampler, etc.).
    """

    type: str = ""
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainConfig:
    optimizer: str = "adamw"
    lr: float = 1.0e-3
    weight_decay: float = 0.0
    warmup_steps: int = 1_000
    total_steps: int = 100_000
    batch_size: int = 64
    eval_every: int = 5_000
    save_every: int = 10_000
    log_every: int = 100
    grad_clip: float | None = 1.0
    ema_decay: float | None = 0.9999  # None = no EMA


@dataclass
class EvalConfig:
    metrics: list[str] = field(
        default_factory=lambda: ["success_rate", "collision_free", "length_ratio"]
    )
    num_samples: int = 100
    visualize: bool = True
    num_visualizations: int = 10


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    rng_seed: int = 0
    data: ComponentConfig = field(default_factory=ComponentConfig)
    model: ComponentConfig = field(default_factory=ComponentConfig)
    network: ComponentConfig = field(default_factory=ComponentConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    sampler: ComponentConfig = field(default_factory=ComponentConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    output_dir: str = "outputs"
    experiment_name: str = "default"

    # ------------------------------------------------------------------ #
    #  Loading & saving                                                   #
    # ------------------------------------------------------------------ #
    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        """Load configuration from a YAML file.

        Pseudocode::

            with open(path) as f:
                raw = yaml.safe_load(f)
            return cls._from_dict(raw)
        """
        raise NotImplementedError  # TODO: implement nested dataclass unfolding

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExperimentConfig":
        """Build from a nested dict (e.g. already parsed YAML)."""
        raise NotImplementedError  # TODO

    def to_yaml(self, path: str | Path) -> None:
        """Serialize back to YAML (for reproducibility logging)."""
        raise NotImplementedError  # TODO

    def to_dict(self) -> dict[str, Any]:
        """Convert back to a plain dict."""
        raise NotImplementedError  # TODO

    # ------------------------------------------------------------------ #
    #  Merging                                                            #
    # ------------------------------------------------------------------ #
    def merge(self, overrides: dict[str, Any]) -> "ExperimentConfig":
        """Return a new config with ``overrides`` applied (shallow per top-level
        key, deep for nested component params).

        Useful for sweeps: base config + per-run overrides.
        """
        raise NotImplementedError  # TODO