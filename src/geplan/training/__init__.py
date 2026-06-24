"""Training pipeline: loss functions, training loop, checkpointing."""

from geplan.training.base import TrainerProtocol
# from geplan.training.trainer import Trainer       # noqa: F401
# from geplan.training.losses import LossRegistry    # noqa: F401
# from geplan.training.checkpoint import CheckpointManager  # noqa: F401

__all__ = ["TrainerProtocol"]