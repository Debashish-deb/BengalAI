"""Pluggable training backends."""

from __future__ import annotations

from banglaai_train.backends.base import TrainingBackend
from banglaai_train.backends.huggingface import HuggingFaceBackend
from banglaai_train.backends.placeholder import PlaceholderBackend

_BACKENDS: dict[str, type[TrainingBackend]] = {
    PlaceholderBackend.name: PlaceholderBackend,
    HuggingFaceBackend.name: HuggingFaceBackend,
}


def get_backend(name: str) -> TrainingBackend:
    try:
        cls = _BACKENDS[name]
    except KeyError as exc:
        known = ", ".join(sorted(_BACKENDS))
        raise ValueError(f"Unknown training backend '{name}'. Known backends: {known}") from exc
    return cls()


__all__ = ["TrainingBackend", "PlaceholderBackend", "HuggingFaceBackend", "get_backend"]
