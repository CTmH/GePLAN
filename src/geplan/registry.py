"""Global component registry for GePLAN.

A two-level mapping ``category -> name -> constructor`` lets every pipeline
component be selected at runtime via YAML config strings, so adding a new
model / network / sampler requires no changes to existing code.

Usage::

    @register("model", "vae")
    class VAE:
        ...

    @register("sampler", "ddpm")
    def make_ddpm_sampler(**kwargs):
        ...

    # later, from config:
    model = build("model", "vae", latent_dim=64, beta=1.0)
"""

from __future__ import annotations

from typing import Any, Callable

# category -> {name -> constructor}
_REGISTRY: dict[str, dict[str, Callable[..., Any]]] = {}


def register(category: str, name: str) -> Callable:
    """Decorator: register ``cls_or_fn`` under ``category/name``.

    Example::

        @register("model", "diffusion")
        class Diffusion:
            def __init__(self, num_steps=1000, schedule="cosine"):
                ...
    """

    def decorator(cls_or_fn: Callable) -> Callable:
        _REGISTRY.setdefault(category, {})[name] = cls_or_fn
        cls_or_fn._geplan_registry = (category, name)  # type: ignore[attr-defined]
        return cls_or_fn

    return decorator


def build(category: str, name: str, **kwargs: Any) -> Any:
    """Look up ``category/name`` in the registry and call the constructor.

    Raises:
        KeyError: if ``name`` is not registered under ``category``, with a
            helpful list of available names.
    """
    available = _REGISTRY.get(category, {})
    if name not in available:
        raise KeyError(
            f"No component '{name}' registered under category '{category}'. "
            f"Available: {sorted(available.keys())}"
        )
    return available[name](**kwargs)


def list_registered(category: str | None = None) -> dict[str, list[str]]:
    """Return a mapping of categories to lists of registered names.

    ``list_registered("model")`` → ``{"model": ["vae", "diffusion", ...]}``.
    """
    if category is not None:
        return {category: sorted(_REGISTRY.get(category, {}).keys())}
    return {cat: sorted(names.keys()) for cat, names in _REGISTRY.items()}


def is_registered(category: str, name: str) -> bool:
    return name in _REGISTRY.get(category, {})