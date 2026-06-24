"""Abstract evaluator protocol.

The ``Evaluator`` runs a batch of generated paths through a set of metrics
and returns a dict of scalar results.  It also supports visualization.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from jaxtyping import Array

from geplan.maps.base import Map
from geplan.constraints.base import Constraint
from geplan.types import PathData


@runtime_checkable
class Evaluator(Protocol):
    """Protocol for path-planning evaluators."""

    def evaluate(
        self,
        paths: list[PathData] | Array,
        maps: list[Map] | Map,
        constraints: list[Constraint] | Constraint | None = None,
    ) -> dict[str, float]:
        """Compute metrics over a set of generated paths.

        Returns a dict mapping metric name → aggregated value (mean over
        paths unless otherwise noted).

        Pseudocode::

            results = {}
            for name in self.metric_names:
                values = [compute_metric(name, path, map, constraints)
                          for path, map in zip(paths, maps)]
                results[name] = np.mean(values)
            return results
        """
        ...

    def visualize(
        self,
        paths: list[PathData],
        maps: list[Map],
        output_dir: str | None = None,
    ):
        """Render paths overlaid on their maps.

        For 2D: matplotlib figure per path (obstacle mask + path line).
        For 3D: 3D projection or sliced views.
        """
        ...