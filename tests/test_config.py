"""Tests for the configuration system."""

from __future__ import annotations

import pytest

from geplan.config import ExperimentConfig, TrainConfig


class TestConfig:
    """Tests for YAML→dataclass loading and merging."""

    def test_from_yaml(self):
        """Load a YAML config and verify defaults are applied."""
        # cfg = ExperimentConfig.from_yaml("configs/default.yaml")
        # assert cfg.rng_seed == 42
        # assert cfg.model.type == "diffusion"
        # assert cfg.training.batch_size == 64
        pytest.skip("Config loading not yet implemented")

    def test_from_yaml_vae(self):
        """Load VAE config and verify model type."""
        # cfg = ExperimentConfig.from_yaml("configs/vae_grid2d.yaml")
        # assert cfg.model.type == "vae"
        # assert cfg.model.params["latent_dim"] == 128
        pytest.skip("Config loading not yet implemented")

    def test_merge_overrides(self):
        """Override top-level values via merge."""
        cfg = ExperimentConfig()
        # cfg2 = cfg.merge({"rng_seed": 999})
        # assert cfg2.rng_seed == 999
        # assert cfg.rng_seed == 0  # original untouched
        pytest.skip("Config merge not yet implemented")

    def test_to_dict_roundtrip(self):
        """``to_dict`` + ``from_dict`` roundtrips the config."""
        pytest.skip("Config serialization not yet implemented")