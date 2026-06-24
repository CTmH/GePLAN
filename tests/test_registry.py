"""Tests for the component registry."""

from __future__ import annotations

import pytest

from geplan.registry import build, is_registered, list_registered, register


class TestRegistry:
    """Tests for register/build behavior."""

    def test_register_and_build(self):
        """Register a dummy component and build it."""
        @register("test_category", "dummy")
        class Dummy:
            def __init__(self, value=0):
                self.value = value

        assert is_registered("test_category", "dummy")
        obj = build("test_category", "dummy", value=42)
        assert obj.value == 42

    def test_build_unknown_raises(self):
        """Building an unregistered component should raise KeyError."""
        with pytest.raises(KeyError, match="not_registered"):
            build("test_category", "not_registered")

    def test_list_registered(self):
        """``list_registered`` returns available names."""
        @register("test_category", "another")
        class Another:
            pass
        names = list_registered("test_category")
        assert "another" in names["test_category"]