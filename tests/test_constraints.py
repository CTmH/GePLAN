"""Tests for constraints — penalty, satisfaction, gradient."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from geplan.constraints.endpoints import EndpointConstraint
from geplan.constraints.collision import CollisionConstraint
from geplan.constraints.smoothness import SmoothnessConstraint


class TestEndpointConstraint:
    """Tests for start/goal matching constraint."""

    def test_penalty_zero_when_perfect(self, waypoint_path, condition):
        """A path starting/exact at start/goal should have ~0 penalty."""
        pytest.skip("EndpointConstraint not yet implemented")
        path = waypoint_path.replace(
            waypoints=jnp.concatenate([
                condition.start[None],
                waypoint_path.waypoints[1:-1],
                condition.goal[None],
            ])
        )
        ec = EndpointConstraint(condition=condition, tolerance=0.01)
        _ = ec.penalty(path, map_obj=None)

    def test_penalty_nonzero_when_off(self, waypoint_path, condition):
        """A path with wrong endpoints should have positive penalty."""
        ec = EndpointConstraint(condition=condition)
        # pen = ec.penalty(waypoint_path, map_obj=None)
        # assert pen > 0
        pytest.skip("EndpointConstraint not yet implemented")

    def test_is_satisfied(self, waypoint_path, condition):
        """Hard check with tolerance."""
        ec = EndpointConstraint(condition=condition, tolerance=0.2)
        # assert ec.is_satisfied(waypoint_path, map_obj=None)
        pytest.skip("EndpointConstraint not yet implemented")


class TestCollisionConstraint:
    """Tests for obstacle-avoidance constraint."""

    def test_free_path_no_penalty(self, waypoint_path, map_2d):
        """A path in free space should have ~0 collision penalty."""
        cc = CollisionConstraint()
        # pen = cc.penalty(waypoint_path, GridMap2D(map_2d))
        # assert pen < 0.1
        pytest.skip("CollisionConstraint not yet implemented")

    def test_collision_path_positive_penalty(self, map_2d):
        """A path going through the wall should have positive penalty."""
        pytest.skip("CollisionConstraint not yet implemented")
        from geplan.types import WaypointPath
        cc = CollisionConstraint()
        collision_path = WaypointPath(
            waypoints=jnp.array([[0.0, 0.4], [0.5, 0.45], [1.0, 0.4]]),
            valid_mask=jnp.ones(3, dtype=bool),
        )
        _ = cc.penalty(collision_path, GridMap2D(map_2d))


class TestSmoothnessConstraint:
    """Tests for path-smoothness constraint."""

    def test_straight_path_smooth(self):
        """A straight line should have ~0 second-order difference."""
        sc = SmoothnessConstraint(weight=1.0)
        # path = WaypointPath(
        #     waypoints=jnp.linspace(0, 1, 5)[:, None] * jnp.array([[1, 1]]),
        #     valid_mask=ones,
        # )
        # pen = sc.penalty(path, None)
        # assert pen < 1e-4
        pytest.skip("SmoothnessConstraint not yet implemented")

    def test_wiggly_path_nonzero(self):
        """A zig-zag path should have positive smoothness penalty."""
        sc = SmoothnessConstraint()
        # zigzag = ... construct oscillating waypoints
        # pen = sc.penalty(zigzag, None)
        # assert pen > 0
        pytest.skip("SmoothnessConstraint not yet implemented")